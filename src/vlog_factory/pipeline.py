"""Run every stage in order, saving state before and after each step that costs money."""

import json
import time
from collections import Counter
from collections.abc import Callable
from typing import Any

from vlog_factory.config import CHANGEABLE, MODELS, ROLES, Role, RunConfig
from vlog_factory.jobs import JobBackend, JobRequest, WorkItem
from vlog_factory.judge import Judge
from vlog_factory.llm import PROMPTS
from vlog_factory.manifest import (
    Attempt,
    JobRecord,
    Manifest,
    ManifestStore,
    Record,
    digest,
)
from vlog_factory.planner import Planner
from vlog_factory.records import Scene, video_order
from vlog_factory.storage import Storage
from vlog_factory.tracing import EventLog

# How often one asset may be lost to preemption before the run pauses.
MAX_LOST_JOBS = 3


class RunPaused(RuntimeError):
    """The run stopped early on purpose. Its state is saved and it can be resumed."""


def input_hash(scenes: list[Scene], config: RunConfig) -> str:
    """What a run was started with, except settings that may change on resume."""
    unrelated = {"estimated_startup_s", "estimated_gen_s"}
    models = {role: spec.model_dump(exclude=unrelated) for role, spec in MODELS.items()}
    settings = config.model_dump(exclude=CHANGEABLE)
    # A run uses one set of prompts from start to end, so its verdicts can be compared.
    uses_llm = config.llm_model or config.judge_model
    prompts = {p.name: p.read_text() for p in sorted(PROMPTS.glob("*.md"))} if uses_llm else {}
    return digest([[s.model_dump() for s in scenes], settings, models, prompts])


class Pipeline:
    def __init__(
        self,
        run_id: str,
        scenes: list[Scene],
        config: RunConfig,
        *,
        storage: Storage,
        store: ManifestStore,
        backend: JobBackend,
        planner: Planner,
        judge: Judge,
        events: EventLog,
        poll_s: float = 15,
        checkpoint: Callable[[str], None] = lambda name: None,
    ) -> None:
        """checkpoint is called at every point where a kill matters. Tests use it to kill the run."""
        self.scenes = {scene.id: scene for scene in scenes}
        self.config = config
        self.storage = storage
        self.store = store
        self.backend = backend
        self.planner = planner
        self.judge = judge
        self.events = events
        self.poll_s = poll_s
        self.checkpoint = checkpoint
        # Both are per process, so a resume gets a fresh allowance.
        self.lost: Counter[str] = Counter()
        self.ended: set[str] = set()

        expected = input_hash(scenes, config)
        saved = store.load()
        if saved and saved.input_hash != expected:
            raise ValueError(
                f"Run {run_id} was started with different scenes, models or settings. Use a new run ID."
            )
        self.manifest = saved or Manifest(
            run_id=run_id,
            input_hash=expected,
            config=config,
            records={scene_id: Record() for scene_id in self.scenes},
        )
        self.manifest.config = config

    def run(self, stop_after: Role = "video") -> Manifest:
        """Run every stage, or stop once the named one is finished."""
        with self.store.lock():
            self.events.add("run_started", version=self.manifest.version)
            self._plan()
            for role in ROLES[: ROLES.index(stop_after) + 1]:
                self._run_stage(role)
            self.events.add("run_finished", gpu_usd=round(self.manifest.gpu_usd, 4))
        return self.manifest

    def step(self, stop_after: Role) -> bool:
        """Do everything that can be done now, without waiting for a Job. True if nothing is left."""
        with self.store.lock():
            self._plan()
            return all(self._run_stage(role, wait=False) for role in ROLES[: ROLES.index(stop_after) + 1])

    def unfinished(self) -> list[Role]:
        """The stages that still have something to make, in order."""
        for number, role in enumerate(ROLES):
            for scene_id in self.targets(role):
                record = self.manifest.records[scene_id]
                if not record.accepted(role) and not record.rejected(role, self.config.max_retries):
                    later = ROLES[number + 1 :]
                    return [role, *(r for r in later if r != "video" or self.config.video_count)]
        return []

    def open_jobs(self) -> list[JobRecord]:
        return [job for job in self.manifest.jobs.values() if job.state == "submitted"]

    def add_agent_cost(self, usd: float) -> None:
        with self.store.lock():
            self.manifest.agent_usd += usd
            self.store.save(self.manifest)

    # --- stages ---------------------------------------------------------------------------------

    def _plan(self) -> None:
        for scene_id, record in self.manifest.records.items():
            if record.plan is None:
                record.plan = self.planner.plan(self.scenes[scene_id])
                self._save("planned")
                self.events.add("planned", record_id=scene_id, planner=record.plan.planner)

    def _run_stage(self, role: Role, wait: bool = True) -> bool:
        """Collect, judge, retry and submit until no asset of this type is left to make.

        Without wait, stop and return False as soon as the next thing to do is wait for a Job.
        """
        while True:
            if not self._settle_jobs(role, wait):
                return False
            self._collect(role)
            self._judge(role)
            # Rejections can add attempts, and for video can bring in a replacement scene.
            self._add_attempts(role)
            waiting = self._pending(role)
            if not waiting:
                return True
            self._submit(role, waiting)

    def targets(self, role: Role) -> list[str]:
        """The scenes that need this asset."""
        if role != "video":
            return list(self.scenes)
        # The first N scenes of the fixed order that are still usable. Until a scene's image is
        # accepted it can't be animated, so the sample is stable once the image stage is over.
        usable = [
            scene_id
            for scene_id in video_order(list(self.scenes), self.config.video_seed)
            if self.manifest.records[scene_id].accepted("image")
            and self.manifest.records[scene_id].accepted("speech")
            and not self.manifest.records[scene_id].rejected("video", self.config.max_retries)
        ]
        return usable[: self.config.video_count]

    def _add_attempts(self, role: Role) -> None:
        added = False
        for scene_id in self.targets(role):
            attempts = self.manifest.records[scene_id].assets.setdefault(role, [])
            if not attempts or (
                attempts[-1].state == "rejected" and len(attempts) <= self.config.max_retries
            ):
                attempts.append(self._new_attempt(role, scene_id, attempts))
                added = True
        if added:
            self._save("attempts_added")

    def _new_attempt(self, role: Role, scene_id: str, earlier: list[Attempt]) -> Attempt:
        record, scene, spec = self.manifest.records[scene_id], self.scenes[scene_id], MODELS[role]
        number = len(earlier) + 1
        settings = dict(spec.settings)
        source_key = None
        if role == "speech":
            # The script never changes, and Kokoro ignores seeds: a retry reads a little slower.
            prompt = scene.narration_text
            settings["speed"] = round(float(settings["speed"]) - 0.05 * (number - 1), 2)
        else:
            prompt = record.plan.image_prompt if role == "image" else record.plan.motion_prompt
            if earlier and earlier[-1].fix:
                prompt = f"{prompt} Correction: {earlier[-1].fix}"
        if role == "video":
            source_key = record.accepted("image").object_key
        recipe = {
            "record": scene_id,
            "role": role,
            "attempt": number,
            "prompt": prompt,
            "seed": int(digest([scene_id, role, number])[:8], 16),
            "settings": settings,
            "model": spec.model,
            "revision": spec.revision,
            "source_key": source_key,
        }
        work_key = digest(recipe)[:20]
        return Attempt(
            number=number,
            work_key=work_key,
            object_key=(
                f"runs/{self.manifest.run_id}/assets/{scene_id}/{role}-{number}-{work_key}.{spec.extension}"
            ),
            **{k: recipe[k] for k in ("prompt", "seed", "settings", "model", "revision", "source_key")},
        )

    # --- Jobs -----------------------------------------------------------------------------------

    def _pending(self, role: Role) -> list[tuple[str, Attempt]]:
        return [
            (scene_id, record.assets[role][-1])
            for scene_id, record in self.manifest.records.items()
            if record.assets.get(role) and record.assets[role][-1].state == "pending"
        ]

    def _job_prefix(self, job: JobRecord) -> str:
        return f"runs/{self.manifest.run_id}/jobs/{job.key}"

    def _submit(self, role: Role, waiting: list[tuple[str, Attempt]]) -> None:
        """Split the work into Jobs, save the intent for all of them, then create them."""
        shards = self.config.split(role, [attempt.work_key for _, attempt in waiting])
        needed = sum(self.config.job_estimate_usd(role, len(keys)) for keys in shards)
        committed = self.manifest.committed_usd
        if committed + needed > self.config.gpu_budget_usd:
            raise RunPaused(
                f"Budget stop: ${committed:.2f} spent, the next {role} Jobs need about ${needed:.2f}, "
                f"and the cap is ${self.config.gpu_budget_usd:.2f}. Resume with a higher --budget."
            )
        for keys in shards:
            # The Job count makes a resubmission after a preemption a new Job, not the old one.
            key = digest([self.manifest.run_id, role, keys, len(self.manifest.jobs)])[:32]
            self.manifest.jobs[key] = JobRecord(
                key=key,
                role=role,
                work_keys=keys,
                platform=self.config.platform,
                preset=self.config.preset(role),
                pricing=self.config.pricing,
                usd_per_hour=self.config.rate(role),
                estimated_usd=self.config.job_estimate_usd(role, len(keys)),
            )
        self._save("intent_saved")
        self._create_intended(role)

    def _create_intended(self, role: Role) -> None:
        """Create every Job that has no ID yet, including any left by a killed process."""
        attempts = {a.work_key: (sid, a) for sid, a in self._pending(role)}
        for job in self.manifest.jobs.values():
            if job.role != role or job.state != "intent":
                continue
            prefix = self._job_prefix(job)
            items = []
            for work_key in job.work_keys:
                scene_id, attempt = attempts[work_key]
                fields = attempt.model_dump(include=set(WorkItem.model_fields))
                items.append(WorkItem(record_id=scene_id, **fields))
            request = JobRequest(
                role=role,
                model=MODELS[role].model,
                revision=MODELS[role].revision,
                platform=job.platform,
                preset=job.preset,
                pricing=job.pricing,
                request_key=f"{prefix}/request.json",
                metrics_key=f"{prefix}/metrics.json",
                items=items,
            )
            self.storage.put(request.request_key, request.model_dump_json(indent=1).encode())
            job.job_id = self.backend.create(request, job.key)
            self.checkpoint("job_created")
            job.state = "submitted"
            self._save("job_id_saved")
            self.events.add("job_submitted", role=role, job_id=job.job_id, items=len(items))

    def _settle_jobs(self, role: Role, wait: bool = True) -> bool:
        """Record how Jobs of this type ended and what they cost. True once none are left running."""
        self._create_intended(role)
        while True:
            still_running = False
            for job in self.manifest.jobs.values():
                if job.role != role or job.state != "submitted":
                    continue
                status = self.backend.status(job.job_id)
                if status.state == "running":
                    still_running = True
                    continue
                job.state, job.outcome, job.billed_s = "ended", status.state, status.billed_s
                job.detail = status.detail
                job.usd = status.billed_s * job.usd_per_hour / 3600
                metrics = self._metrics(job)
                job.load_s, job.peak_vram_gb = metrics.get("load_s"), metrics.get("peak_vram_gb")
                self.ended.add(job.key)
                self._save("job_ended")
                self.events.add(
                    "job_ended", role=role, job_id=job.job_id, outcome=job.outcome, usd=round(job.usd, 4)
                )
            if not still_running:
                return True
            if not wait:
                return False
            time.sleep(self.poll_s)

    def _metrics(self, job: JobRecord) -> dict[str, Any]:
        raw = self.storage.get(f"{self._job_prefix(job)}/metrics.json")
        return json.loads(raw) if raw else {}

    def _collect(self, role: Role) -> None:
        """Find the files that ended Jobs left in storage."""
        jobs = [j for j in self.manifest.jobs.values() if j.role == role and j.state == "ended"]
        metrics: dict[str, dict] = {}
        for scene_id, attempt in self._pending(role):
            tried = [job for job in jobs if attempt.work_key in job.work_keys]
            if not tried:
                continue
            if not self.storage.exists(attempt.object_key):
                self._check_loss(scene_id, role, attempt, tried[-1])
                continue
            attempt.state = "generated"
            attempt.job_key = tried[-1].key
            for job in tried:
                if job.key not in metrics:
                    metrics[job.key] = self._metrics(job)
                if attempt.work_key in metrics[job.key].get("gen_s", {}):
                    attempt.job_key = job.key
                    attempt.gen_s = metrics[job.key]["gen_s"][attempt.work_key]
                    attempt.checks = metrics[job.key].get("checks", {}).get(attempt.work_key, {})
        self._save("outputs_collected")

    def _check_loss(self, scene_id: str, role: Role, attempt: Attempt, job: JobRecord) -> None:
        """Retry after a preemption. Pause after anything else: a broken worker fails every time."""
        if job.key not in self.ended:
            return  # it ended before this process started: the user has chosen to resume
        self.lost[attempt.work_key] += 1
        if job.outcome == "preempted" and self.lost[attempt.work_key] < MAX_LOST_JOBS:
            return
        self._save("paused")
        if job.outcome == "no-capacity":
            raise RunPaused(
                f"Nebius had no free {job.platform} machine ({job.pricing}) for the {role} Job, so "
                "nothing ran and it cost nothing. Resume later, or on another machine type with --gpu."
            )
        raise RunPaused(
            f"{role} Job {job.job_id} ended ({job.outcome}) without the file for {scene_id}. "
            f"{job.detail}\nRead its logs: nebius ai job logs {job.job_id}\nThen resume the run."
        )

    def _judge(self, role: Role) -> None:
        for scene_id, record in self.manifest.records.items():
            attempts = record.assets.get(role)
            if not attempts or attempts[-1].state != "generated":
                continue
            attempt = attempts[-1]
            data = self.storage.get(attempt.object_key)
            verdict = self.judge.review(role, self.scenes[scene_id], attempt, data)
            attempt.state = "accepted" if verdict.passed else "rejected"
            attempt.reasons, attempt.fix, attempt.judge_usd = verdict.reasons, verdict.fix, verdict.usd
            attempt.judge, attempt.answers = verdict.judge, verdict.answers
            self._save("verdict_saved")
            self.events.add(
                "judged",
                record_id=scene_id,
                role=role,
                attempt=attempt.number,
                verdict=attempt.state,
                **({"reasons": attempt.reasons} if attempt.reasons else {}),
            )

    def _save(self, name: str) -> None:
        self.store.save(self.manifest)
        self.checkpoint(name)
