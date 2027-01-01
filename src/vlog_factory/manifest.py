"""The saved state of a run. Everything needed to resume is in here."""

import fcntl
import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from vlog_factory.config import Pricing, Role, RunConfig
from vlog_factory.storage import Storage, write_atomic


def digest(value: object) -> str:
    """A stable hash of any JSON value."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class Plan(BaseModel):
    image_prompt: str
    motion_prompt: str
    planner: str
    llm_usd: float = 0.0


class Attempt(BaseModel):
    """One try at one asset. work_key covers everything that decides the output."""

    number: int
    work_key: str
    prompt: str
    seed: int
    settings: dict[str, int | float | str]
    model: str
    revision: str
    source_key: str | None = None  # the approved keyframe, for video
    object_key: str
    state: Literal["pending", "generated", "accepted", "rejected"] = "pending"
    gen_s: float | None = None
    job_key: str | None = None  # the Job that produced the file
    checks: dict[str, Any] = Field(default_factory=dict)  # what the worker measured
    reasons: list[str] = Field(default_factory=list)
    fix: str = ""
    judge_usd: float = 0.0
    judge: str = ""  # what gave the verdict
    answers: dict[str, Any] = Field(default_factory=dict)  # the judge model's full answers


class Record(BaseModel):
    plan: Plan | None = None
    assets: dict[Role, list[Attempt]] = Field(default_factory=dict)

    def accepted(self, role: Role) -> Attempt | None:
        attempts = self.assets.get(role, [])
        return attempts[-1] if attempts and attempts[-1].state == "accepted" else None

    def rejected(self, role: Role, max_retries: int) -> bool:
        attempts = self.assets.get(role, [])
        return len(attempts) > max_retries and attempts[-1].state == "rejected"


class JobRecord(BaseModel):
    """intent: saved before submitting. submitted: has an ID. ended: final state and cost known."""

    key: str  # also the idempotency key sent to the backend
    role: Role
    work_keys: list[str]
    platform: str
    preset: str
    pricing: Pricing
    usd_per_hour: float
    estimated_usd: float
    state: Literal["intent", "submitted", "ended"] = "intent"
    job_id: str | None = None
    outcome: Literal["completed", "failed", "preempted", "cancelled", "no-capacity"] | None = None
    detail: str = ""
    billed_s: float = 0.0
    load_s: float | None = None
    peak_vram_gb: float | None = None
    usd: float = 0.0


class Manifest(BaseModel):
    run_id: str
    input_hash: str
    config: RunConfig
    version: int = 0
    records: dict[str, Record]
    jobs: dict[str, JobRecord] = Field(default_factory=dict)
    approved: list[Role] = Field(default_factory=list)  # stages a person let the agent start
    agent_usd: float = 0.0  # the agent's own LLM calls

    @property
    def gpu_usd(self) -> float:
        return sum(job.usd for job in self.jobs.values())

    @property
    def llm_usd(self) -> float:
        """Planning, judging and the agent. Not part of the GPU budget."""
        records = self.records.values()
        judging = sum(a.judge_usd for r in records for tries in r.assets.values() for a in tries)
        return self.agent_usd + judging + sum(r.plan.llm_usd for r in records if r.plan)

    @property
    def committed_usd(self) -> float:
        """Spent so far, plus the estimate for every Job that hasn't ended."""
        return sum(job.usd if job.state == "ended" else job.estimated_usd for job in self.jobs.values())


class ManifestStore:
    """Saves to the local run folder first, then to storage. Loads whichever is newer."""

    def __init__(self, folder: Path, storage: Storage, run_id: str) -> None:
        self.folder = folder
        self.path = folder / "manifest.json"
        self.storage = storage
        self.key = f"runs/{run_id}/manifest.json"

    def load(self) -> Manifest | None:
        local = self.path.read_bytes() if self.path.is_file() else None
        found = [Manifest.model_validate_json(raw) for raw in (local, self.storage.get(self.key)) if raw]
        return max(found, key=lambda manifest: manifest.version, default=None)

    def save(self, manifest: Manifest) -> None:
        manifest.version += 1
        data = manifest.model_dump_json(indent=1).encode()
        write_atomic(self.path, data)
        self.storage.put(self.key, data)

    @contextmanager
    def lock(self) -> Iterator[None]:
        """Stop two processes on this computer from driving the same run."""
        self.folder.mkdir(parents=True, exist_ok=True)
        with (self.folder / ".lock").open("w") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("Another process is already working on this run.") from None
            yield
