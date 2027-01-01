"""Turn scene records into an illustrated, narrated animal vlog on GPU Jobs."""

import json
import os
import re
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from vlog_factory.agent import run_agent, scripted_model
from vlog_factory.config import MODELS, ROLES, Gpu, Pricing, Role, RunConfig
from vlog_factory.jobs import FakeBackend, JobBackend, JobRequest
from vlog_factory.judge import FakeJudge, TechnicalJudge, VisionJudge
from vlog_factory.llm import DEFAULT_MODEL, LLM, connect
from vlog_factory.manifest import Manifest, ManifestStore
from vlog_factory.nebius import NebiusBackend
from vlog_factory.pipeline import Pipeline, RunPaused
from vlog_factory.planner import LLMPlanner, TemplatePlanner
from vlog_factory.records import load_scenes
from vlog_factory.storage import LocalStorage, S3Storage, Storage, write_atomic
from vlog_factory.tracing import EventLog, build_traces, record_status

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
console = Console()

RUNS = Path("runs")
CSV = Path("data/vlog_scenes.csv")
CsvOption = Annotated[Path, typer.Option("--csv", exists=True, dir_okay=False, help="Scene CSV.")]
RunId = Annotated[str, typer.Option("--run-id", help="Names the run. Reuse it to resume.")]
Limit = Annotated[int | None, typer.Option(min=1, help="Use only the first N scenes.")]
Videos = Annotated[int, typer.Option(min=0, help="How many scenes get a video.")]
PricingOption = Annotated[Pricing, typer.Option(help="spot is cheaper but can be interrupted.")]
GpuOption = Annotated[Gpu, typer.Option(help="Machine type. Try another if none are free.")]
VideoPreset = Annotated[str | None, typer.Option(help="A bigger machine for video Jobs.")]
StopAfter = Annotated[Role, typer.Option(help="Stop once this stage is finished.")]
BackendOption = Annotated[str | None, typer.Option(help="Only needed if the run isn't on this computer.")]

UseLLM = Annotated[bool, typer.Option("--llm/--no-llm", help="Real runs: plan and judge with an LLM.")]
LLMModel = Annotated[str, typer.Option(help="Plans scenes and runs the agent.")]
JudgeModel = Annotated[str, typer.Option(help="Looks at images and videos.")]


def say(message: str) -> None:
    console.print(message, markup=False, highlight=False, soft_wrap=True)


def fail(message: object) -> typer.Exit:
    console.print(f"[red]{message}[/red]")
    return typer.Exit(1)


def saved_backend(run_id: str) -> str | None:
    """Which backend a run on this computer used."""
    path = RUNS / run_id / "manifest.json"
    return json.loads(path.read_bytes())["config"]["backend"] if path.is_file() else None


def bucket_name() -> str:
    load_dotenv(Path(".env"))
    bucket = os.getenv("BUCKET", "").strip()
    if not bucket:
        raise fail("Set BUCKET in .env to your Object Storage bucket name.")
    return bucket


def open_store(run_id: str, backend: str) -> ManifestStore:
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,35}[a-z0-9]", run_id):
        raise fail("Use 2-37 lowercase letters, digits or hyphens for the run ID.")
    folder = RUNS / run_id
    storage = S3Storage(bucket_name()) if backend == "nebius" else LocalStorage(folder / "bucket")
    return ManifestStore(folder, storage, run_id)


def open_run(run_id: str, backend: str | None) -> tuple[ManifestStore, Manifest]:
    store = open_store(run_id, backend or saved_backend(run_id) or "fake")
    manifest = store.load()
    if manifest is None:
        raise fail(f"No run named {run_id}. If it is only in the bucket, add --backend nebius.")
    return store, manifest


def is_s3(storage: Storage) -> bool:
    return not isinstance(storage, LocalStorage)


def make_backend(store: ManifestStore) -> JobBackend:
    if is_s3(store.storage):
        return NebiusBackend(store.storage.bucket, say=say)
    return FakeBackend(store.storage)


def open_llm(name: str | None, needs_images: bool = False) -> LLM | None:
    return connect(name, needs_images) if name else None


def build_pipeline(
    store: ManifestStore, run_id: str, csv: Path, limit: int | None, config: RunConfig
) -> Pipeline:
    real = config.backend == "nebius"
    config.rate("video")  # refuses an unknown machine or price before anything starts
    planner_llm, judge_llm = open_llm(config.llm_model), open_llm(config.judge_model, needs_images=True)
    if judge_llm:
        judge = VisionJudge(judge_llm, store.storage)
    else:
        judge = TechnicalJudge() if real else FakeJudge()
    pipeline = Pipeline(
        run_id,
        load_scenes(csv, limit),
        config,
        storage=store.storage,
        store=store,
        backend=make_backend(store),
        planner=LLMPlanner(planner_llm) if planner_llm else TemplatePlanner(),
        judge=judge,
        events=EventLog(store.folder / "events.jsonl", say if real else None),
        poll_s=15 if real else 0,
    )
    # Keep the scenes this run started with, so editing the CSV later can't block a resume.
    if not (copy := store.folder / "scenes.csv").exists():
        write_atomic(copy, csv.read_bytes())
    return pipeline


@contextmanager
def clear_errors(run_id: str) -> Iterator[None]:
    try:
        yield
    except KeyboardInterrupt:
        raise fail(f"Stopped. GPU Jobs may still be running. Resume or clean up run {run_id}.") from None
    except (RunPaused, ValueError) as error:
        raise fail(error) from None
    except Exception as error:
        raise fail(
            f"{type(error).__name__}: {error}\nThe run's state is saved, so it can be resumed."
        ) from error


def finish(store: ManifestStore, manifest: Manifest) -> None:
    for record_id, trace in build_traces(manifest).items():
        key = f"runs/{manifest.run_id}/traces/{record_id}.json"
        store.storage.put(key, json.dumps(trace, indent=1).encode())
    show(manifest)


def execute(
    store: ManifestStore, run_id: str, csv: Path, limit: int | None, config: RunConfig, stop_after: Role
) -> None:
    with clear_errors(run_id):
        manifest = build_pipeline(store, run_id, csv, limit, config).run(stop_after)
        finish(store, manifest)


def show(manifest: Manifest) -> None:
    table = Table("asset", "accepted", "rejected", "attempts", title=f"Run {manifest.run_id}")
    records = manifest.records.values()
    for role in ROLES:
        table.add_row(
            role,
            str(sum(r.accepted(role) is not None for r in records)),
            str(sum(r.rejected(role, manifest.config.max_retries) for r in records)),
            str(sum(len(r.assets.get(role, [])) for r in records)),
        )
    console.print(table)
    if manifest.config.backend != "fake" and manifest.jobs:
        console.print(job_table(manifest))
    for record_id, record in manifest.records.items():
        for role, attempts in record.assets.items():
            for attempt in attempts:
                if attempt.state == "rejected":
                    say(
                        f"rejected: {record_id} {role} attempt {attempt.number}: {'; '.join(attempt.reasons)}"
                    )
    states = Counter(record_status(manifest, record_id) for record_id in manifest.records)
    console.print("Records:", ", ".join(f"{n} {state}" for state, n in sorted(states.items())))
    simulated = " (simulated)" if manifest.config.backend == "fake" else ""
    console.print(f"Jobs: {len(manifest.jobs)}. GPU cost: ${manifest.gpu_usd:.2f}{simulated}")
    if manifest.llm_usd:
        console.print(f"LLM cost: ${manifest.llm_usd:.4f}")


def job_table(manifest: Manifest) -> Table:
    table = Table("Job", "asset", "state", "billed s", "load s", "s per asset", "GPU GB", "USD")
    attempts = [a for r in manifest.records.values() for tries in r.assets.values() for a in tries]
    for job in manifest.jobs.values():
        made = [a.gen_s for a in attempts if a.job_key == job.key and a.gen_s]
        table.add_row(
            job.job_id or "-",
            job.role,
            job.outcome or job.state,
            f"{job.billed_s:.0f}",
            "-" if job.load_s is None else f"{job.load_s:.0f}",
            f"{sum(made) / len(made):.1f}" if made else "-",
            "-" if job.peak_vram_gb is None else f"{job.peak_vram_gb:.1f}",
            f"{job.usd:.3f}",
        )
    return table


@app.command()
def plan(
    csv: CsvOption = CSV,
    limit: Limit = None,
    videos: Videos = 10,
    pricing: PricingOption = "spot",
    gpu: GpuOption = "l40s",
    video_preset: VideoPreset = None,
) -> None:
    """Check the CSV and estimate the GPU cost, before any retries. Starts nothing."""
    try:
        scenes = load_scenes(csv, limit)
        config = RunConfig(video_count=videos, pricing=pricing, gpu=gpu, video_preset=video_preset)
        total = estimate(config, len(scenes), show_lines=True)
    except ValueError as error:
        raise fail(error) from None
    console.print(f"{len(scenes)} valid scenes. About ${total:.2f} at {pricing} prices.")


def estimate(config: RunConfig, scenes: int, stop_after: Role = "video", show_lines: bool = False) -> float:
    total = 0.0
    for role in ROLES[: ROLES.index(stop_after) + 1]:
        count = min(config.video_count, scenes) if role == "video" else scenes
        jobs, usd = config.split(role, [""] * count), config.stage_estimate_usd(role, count)
        total += usd
        if show_lines:
            console.print(f"{role}: {count} in {len(jobs)} Jobs, about ${usd:.2f}")
    return total


@app.command()
def check(
    pricing: PricingOption = "spot",
    gpu: GpuOption = "l40s",
    video_preset: VideoPreset = None,
    llm: UseLLM = True,
    llm_model: LLMModel = DEFAULT_MODEL,
    judge_model: JudgeModel = DEFAULT_MODEL,
) -> None:
    """Check the bucket, sign-in, Job requests and language models. Creates no Job and costs nothing."""
    storage = S3Storage(bucket_name())
    config = RunConfig(backend="nebius", pricing=pricing, gpu=gpu, video_preset=video_preset)
    try:
        config.rate("video")
        storage.put("vlog-factory-check.txt", b"ok")
        if storage.get("vlog-factory-check.txt") != b"ok":
            raise fail("The bucket did not return the test file.")
        console.print(f"Bucket {storage.bucket}: can write and read")
        backend = NebiusBackend(storage.bucket, say=say)
        for role in ROLES:
            spec = MODELS[role]
            request = JobRequest(
                role=role,
                model=spec.model,
                revision=spec.revision,
                platform=config.platform,
                preset=config.preset(role),
                pricing=pricing,
                request_key="check/request.json",
                metrics_key="check/metrics.json",
                items=[],
            )
            answer = backend.validate(request)
            console.print(
                f"{role}: request accepted for {request.platform} {request.preset}, {pricing}, "
                f"in {answer['region']}. About ${config.rate(role):.2f}/h"
            )
        for use, name in [("planner", llm_model), ("judge", judge_model)] if llm else []:
            found = connect(name, needs_images=use == "judge")
            console.print(
                f"{use}: {name}, ${found.usd_in * 1e6:.2f} in and ${found.usd_out * 1e6:.2f} out "
                "per million tokens"
            )
    except typer.Exit:
        raise
    except Exception as error:
        raise fail(f"{type(error).__name__}: {error}") from None
    console.print("[green]Ready.[/green]")


def check_backend(run_id: str, backend: str) -> None:
    if backend not in {"fake", "nebius"}:
        raise fail("The backend is fake or nebius.")
    if (used := saved_backend(run_id)) and used != backend:
        raise fail(f"Run {run_id} already exists with the {used} backend. Use a new run ID.")


@app.command()
def run(
    run_id: RunId,
    backend: Annotated[str, typer.Option(help="fake (no GPU) or nebius (paid).")] = "fake",
    csv: CsvOption = CSV,
    limit: Limit = None,
    videos: Videos = 10,
    budget: Annotated[float, typer.Option(min=0.01, help="GPU spending cap in USD.")] = 5.0,
    pricing: PricingOption = "spot",
    gpu: GpuOption = "l40s",
    video_preset: VideoPreset = None,
    stop_after: StopAfter = "video",
    llm: UseLLM = True,
    llm_model: LLMModel = DEFAULT_MODEL,
    judge_model: JudgeModel = DEFAULT_MODEL,
    yes: Annotated[bool, typer.Option("--yes", help="Don't ask before starting paid Jobs.")] = False,
) -> None:
    """Start a run, or continue it if the run ID and settings are the same."""
    check_backend(run_id, backend)
    use_llm = llm and backend == "nebius"
    try:
        config = RunConfig(
            backend=backend,
            video_count=videos,
            gpu_budget_usd=budget,
            pricing=pricing,
            gpu=gpu,
            video_preset=video_preset,
            llm_model=llm_model if use_llm else None,
            judge_model=judge_model if use_llm else None,
        )
        if backend == "nebius" and not yes:
            usd = estimate(config, len(load_scenes(csv, limit)), stop_after, show_lines=True)
            typer.confirm(f"Start paid GPU Jobs, about ${usd:.2f} in total?", abort=True)
    except ValueError as error:
        raise fail(error) from None
    execute(open_store(run_id, backend), run_id, csv, limit, config, stop_after)


@app.command()
def resume(
    run_id: RunId,
    csv: Annotated[
        Path | None,
        typer.Option("--csv", exists=True, dir_okay=False, help="Default: the run's own saved copy."),
    ] = None,
    budget: Annotated[float | None, typer.Option(min=0.01, help="Change the GPU cap.")] = None,
    pricing: Annotated[Pricing | None, typer.Option(help="Change the GPU pricing.")] = None,
    gpu: Annotated[Gpu | None, typer.Option(help="Change the machine type.")] = None,
    video_preset: VideoPreset = None,
    stop_after: StopAfter = "video",
    backend: BackendOption = None,
) -> None:
    """Continue an interrupted run with its saved settings."""
    store, manifest = open_run(run_id, backend)
    config = changed(manifest.config, budget, pricing, gpu, video_preset)
    execute(store, run_id, saved_scenes(store, csv), len(manifest.records), config, stop_after)


def changed(
    config: RunConfig,
    budget: float | None,
    pricing: Pricing | None,
    gpu: Gpu | None,
    video_preset: str | None = None,
) -> RunConfig:
    """The run's saved settings, with any that the user gave again."""
    changes = {"gpu_budget_usd": budget, "pricing": pricing, "gpu": gpu, "video_preset": video_preset}
    changes = {name: value for name, value in changes.items() if value is not None}
    if gpu and gpu != config.gpu:
        changes.setdefault("video_preset", None)  # each machine type has its own presets
    return config.model_copy(update=changes)


def saved_scenes(store: ManifestStore, csv: Path | None) -> Path:
    saved = store.folder / "scenes.csv"
    return csv or (saved if saved.is_file() else CSV)


@app.command()
def agent(
    run_id: RunId,
    backend: Annotated[str, typer.Option(help="fake (no GPU, no LLM) or nebius (paid).")] = "fake",
    csv: CsvOption = CSV,
    limit: Limit = 10,
    videos: Videos = 2,
    budget: Annotated[float | None, typer.Option(min=0.01, help="GPU cap in USD. New runs: 3.")] = None,
    pricing: Annotated[Pricing | None, typer.Option(help="New runs: spot.")] = None,
    gpu: Annotated[Gpu | None, typer.Option(help="Machine type. New runs: l40s.")] = None,
    llm_model: LLMModel = DEFAULT_MODEL,
    judge_model: JudgeModel = DEFAULT_MODEL,
    yes: Annotated[bool, typer.Option("--yes", help="Don't ask before each stage.")] = False,
) -> None:
    """Let the agent do a run. It asks you before each paid stage. Repeat the command to continue."""
    check_backend(run_id, backend)
    store, real = open_store(run_id, backend), backend == "nebius"
    with clear_errors(run_id):
        if manifest := store.load():
            # An existing run keeps its own size and models. Only these three can change.
            config, limit = changed(manifest.config, budget, pricing, gpu), len(manifest.records)
            csv = saved_scenes(store, None)
        else:
            config = RunConfig(
                backend=backend,
                video_count=videos,
                gpu_budget_usd=budget or 3.0,
                pricing=pricing or "spot",
                gpu=gpu or "l40s",
                llm_model=llm_model if real else None,
                judge_model=judge_model if real else None,
            )
        pipeline = build_pipeline(store, run_id, csv, limit, config)

        def approve(stage: Role, usd: float) -> bool:
            if not real or yes:
                return True
            if stage != "image":
                console.print(
                    f"{copy_files(store, pipeline.manifest)} files to look at: {store.folder}/files"
                )
            return typer.confirm(f"Start the {stage} stage, about ${usd:.2f} before any retries?")

        brain = open_llm(llm_model) if real else None
        model, cost = (brain.model, brain.cost) if brain else (scripted_model(), lambda usage: 0.0)
        report = run_agent(pipeline, model, approve, cost)
        finish(store, pipeline.manifest)
        console.print("\nAgent's report (the table above is the measured result):")
        say(report)
        if pipeline.unfinished():
            console.print("[yellow]The run is not finished. Repeat the command to continue.[/yellow]")


@app.command()
def judge(
    run_id: RunId,
    judge_model: JudgeModel = DEFAULT_MODEL,
    backend: BackendOption = None,
) -> None:
    """Try the AI judge on a run's existing images and videos. Needs no GPU and changes nothing."""
    store, manifest = open_run(run_id, backend)
    bucket_name()  # loads .env
    with clear_errors(run_id):
        reviewer = VisionJudge(connect(judge_model, needs_images=True), store.storage)
        scenes = {scene.id: scene for scene in load_scenes(saved_scenes(store, None))}
        table, results, usd = Table("scene", "asset", "try", "verdict", "why"), [], 0.0
        for record_id, record in manifest.records.items():
            for role in ("image", "video"):
                for attempt in record.assets.get(role, []):
                    data = store.storage.get(attempt.object_key)
                    if data is None:
                        continue
                    verdict = reviewer.review(role, scenes[record_id], attempt, data)
                    usd += verdict.usd
                    word = "accept" if verdict.passed else "reject"
                    table.add_row(record_id, role, str(attempt.number), word, "; ".join(verdict.reasons))
                    results.append(
                        {"record_id": record_id, "role": role, "attempt": attempt.number}
                        | verdict.model_dump()
                    )
        path = store.folder / "judge-trial.json"
        write_atomic(path, json.dumps(results, indent=1).encode())
    console.print(table)
    console.print(f"LLM cost: ${usd:.4f}. Full answers: {path}")


@app.command()
def status(run_id: RunId, backend: BackendOption = None) -> None:
    """Show the saved state of a run, its Jobs and any problems."""
    show(open_run(run_id, backend)[1])


@app.command()
def fetch(run_id: RunId, backend: BackendOption = None) -> None:
    """Copy a run's generated files to runs/<run-id>/files, to look at and listen to."""
    store, manifest = open_run(run_id, backend)
    console.print(f"{copy_files(store, manifest)} files in {store.folder / 'files'}")


def copy_files(store: ManifestStore, manifest: Manifest) -> int:
    folder, copied = store.folder / "files", 0
    for record_id, record in manifest.records.items():
        for role, attempts in record.assets.items():
            for attempt in attempts:
                name = f"{record_id}-{role}-{attempt.number}"
                files = {name + Path(attempt.object_key).suffix: attempt.object_key}
                for still, key in attempt.checks.get("stills", {}).items():
                    files[f"{name}-{still}.png"] = key
                for filename, key in files.items():
                    if data := store.storage.get(key):
                        write_atomic(folder / filename, data)
                        copied += 1
    return copied


@app.command()
def cleanup(run_id: RunId, backend: BackendOption = None) -> None:
    """Cancel this run's unfinished Jobs. Finished Jobs and files are left alone."""
    store, manifest = open_run(run_id, backend)
    jobs = make_backend(store)
    open_jobs = [job for job in manifest.jobs.values() if job.state != "ended"]
    for job in open_jobs:
        if job.job_id is None:
            console.print(
                f"[yellow]{job.role} Job vlog-{job.role}-{job.key[:12]} may have been created "
                "before its ID was saved. Look for that name in the Nebius console.[/yellow]"
            )
            continue
        try:
            if jobs.status(job.job_id).state == "running":
                jobs.cancel(job.job_id)
                console.print(f"{job.job_id}: cancel requested")
        except Exception as error:
            console.print(f"[red]{job.job_id}: {error}[/red]")
    if not open_jobs:
        console.print("No unfinished Jobs.")
