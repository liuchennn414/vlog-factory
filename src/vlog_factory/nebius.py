"""Run workers as Nebius GPU Jobs, signed in with your Nebius CLI profile."""

import os
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from vlog_factory.config import Role
from vlog_factory.jobs import JobRequest, JobStatus

# The course worker image, pinned by digest. It has PyTorch, Diffusers, Kokoro and ffmpeg.
WORKER_IMAGE = (
    "docker.io/mnrozhkov/santa-worker@sha256:64aae5c286fa3e1d7f018591050db17087ce080595d160759f792492375d6bc0"
)
WORKERS = Path(__file__).parent / "workers"
# Hard stops, so a stuck worker can't bill for hours.
TIMEOUTS: dict[Role, str] = {"image": "30m", "speech": "30m", "video": "120m"}
TERMINAL = {"COMPLETED", "FAILED", "ERROR", "CANCELLED", "DELETING"}
MAX_STATUS_ERRORS = 5


def parse_time(value: object) -> datetime | None:
    return datetime.fromisoformat(value) if isinstance(value, str) and value else None


def read_status(record: dict[str, Any], now: datetime | None = None) -> JobStatus:
    """Translate a Nebius Job record. billed_s runs from creation to the end, as in the course.

    That includes waiting for a machine, so it can overstate the cost but never hide any.
    """
    status = record.get("status") or {}
    state = status.get("state") or ""
    if state not in TERMINAL:
        return JobStatus(state="running", detail=state)
    details = status.get("state_details") or {}
    code = str(details.get("code") or "")
    started = parse_time(status.get("started_at"))
    created = parse_time((record.get("metadata") or {}).get("created_at"))
    finished = parse_time(status.get("finished_at")) or now or datetime.now(UTC)
    never_ran = started is None and code.lower() == "notenoughresources"
    if state == "COMPLETED":
        outcome = "completed"
    elif state in {"CANCELLED", "DELETING"}:
        outcome = "cancelled"
    elif never_ran:
        outcome = "no-capacity"
    else:
        outcome = "preempted" if code.lower() == "preempted" else "failed"
    return JobStatus(
        state=outcome,
        billed_s=0.0 if never_ran or created is None else max(0.0, (finished - created).total_seconds()),
        detail=" ".join(part for part in (code, str(details.get("message") or "")[:300]) if part),
    )


class NebiusBackend:
    def __init__(self, bucket: str, *, say: Callable[[str], None] = print, sdk: Any = None) -> None:
        if sdk is None:
            import nebius_serverless as sdk
        self.sdk = sdk
        self.bucket = bucket
        self.say = say
        self.seen: dict[str, str] = {}

    def job_spec(self, request: JobRequest, name: str) -> Any:
        script = f"{request.role}_worker.py"
        return self.sdk.JobSpec(
            name=name,
            image=WORKER_IMAGE,
            command=["python", f"/opt/vlog/{script}", f"/data/{request.request_key}"],
            platform=request.platform,
            preset=request.preset,
            pricing=request.pricing,
            timeout=TIMEOUTS[request.role],
            disk="150Gi",
            volumes=[f"s3://{self.bucket}:/data:rw"],
            inject_files=[f"{WORKERS / file}:/opt/vlog/{file}" for file in ("worker_common.py", script)],
            subnet_id=os.getenv("NEBIUS_SUBNET_ID") or None,
        )

    def create(self, request: JobRequest, idempotency_key: str) -> str:
        name = f"vlog-{request.role}-{idempotency_key[:12]}"
        job = self.sdk.Job(self.job_spec(request, name))
        job.create(idempotency_key=idempotency_key, quiet=True)
        self.say(f"{job.id} created: {request.role}, {len(request.items)} items, {request.pricing}")
        return job.id

    def validate(self, request: JobRequest) -> dict[str, Any]:
        """Ask Nebius to check the Job request. Creates nothing and costs nothing."""
        return self.sdk.Job(self.job_spec(request, f"vlog-{request.role}-check")).dry_run(server=True)

    def status(self, job_id: str) -> JobStatus:
        for attempt in range(1, MAX_STATUS_ERRORS + 1):
            try:
                record = self.sdk.jobs.get(job_id, quiet=True).record
                break
            except self.sdk.TransportError:
                # A network blip while waiting is normal. The Job itself keeps running.
                if attempt == MAX_STATUS_ERRORS:
                    raise
                time.sleep(5 * attempt)
        status = read_status(record)
        label = status.detail if status.state == "running" else f"{status.state} {status.detail}".strip()
        if self.seen.get(job_id) != label:
            self.seen[job_id] = label
            self.say(f"{job_id} {label}")
        return status

    def cancel(self, job_id: str) -> None:
        self.sdk.jobs.get(job_id, quiet=True).cancel(quiet=True)
