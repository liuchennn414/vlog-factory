"""GPU Jobs behind one small interface, plus a fake backend that needs no GPU.

A worker reads request.json, writes each file to its object_key, skips files that already exist,
and updates metrics.json after every item:
{"load_s": 30.1, "gen_s": {"<work_key>": 4.4}, "checks": {"<work_key>": {...}}}.
"""

import io
import json
from typing import Literal, Protocol

from PIL import Image
from pydantic import BaseModel

from vlog_factory.config import MODELS, Pricing, Role
from vlog_factory.storage import Storage

JobState = Literal["running", "completed", "failed", "preempted", "cancelled", "no-capacity"]


class WorkItem(BaseModel):
    work_key: str
    record_id: str
    prompt: str
    seed: int
    settings: dict[str, int | float | str]
    source_key: str | None
    object_key: str


class JobRequest(BaseModel):
    role: Role
    model: str
    revision: str
    platform: str
    preset: str
    pricing: Pricing
    request_key: str
    metrics_key: str
    items: list[WorkItem]


class JobStatus(BaseModel):
    state: JobState
    billed_s: float = 0.0
    detail: str = ""


class JobBackend(Protocol):
    def create(self, request: JobRequest, idempotency_key: str) -> str:
        """Start a Job and return its ID. The same key always returns the same Job."""
        ...

    def status(self, job_id: str) -> JobStatus: ...

    def cancel(self, job_id: str) -> None: ...


class FakeBackend:
    """Writes placeholder files. Its state is in storage, so it survives a killed process.

    interrupt maps a Job number (1 is the first Job created) to how many items it finishes
    before it is preempted. generation_log lists every file it made, to prove nothing is repeated.
    """

    LOG = "fake-backend/generated.json"

    def __init__(self, storage: Storage, interrupt: dict[int, int] | None = None) -> None:
        self.storage = storage
        self.interrupt = interrupt or {}

    def _read(self, key: str, default: object) -> object:
        raw = self.storage.get(key)
        return json.loads(raw) if raw else default

    def _write(self, key: str, value: object) -> None:
        self.storage.put(key, json.dumps(value).encode())

    @property
    def jobs(self) -> dict[str, str]:
        """idempotency key -> Job ID"""
        return self._read("fake-backend/jobs.json", {})

    @property
    def generation_log(self) -> list[str]:
        return self._read(self.LOG, [])

    def create(self, request: JobRequest, idempotency_key: str) -> str:
        jobs = self.jobs
        if idempotency_key not in jobs:
            jobs[idempotency_key] = f"fakejob-{len(jobs) + 1:04d}"
            self._write(f"fake-backend/{jobs[idempotency_key]}.json", request.model_dump())
            self._write("fake-backend/jobs.json", jobs)
        return jobs[idempotency_key]

    def status(self, job_id: str) -> JobStatus:
        result_key = f"fake-backend/{job_id}-result.json"
        if saved := self._read(result_key, None):
            return JobStatus.model_validate(saved)
        request = JobRequest.model_validate(self._read(f"fake-backend/{job_id}.json", None))
        status = self._work(request, self.interrupt.get(int(job_id.split("-")[1])))
        self._write(result_key, status.model_dump())
        return status

    def cancel(self, job_id: str) -> None:
        self._write(f"fake-backend/{job_id}-result.json", JobStatus(state="cancelled").model_dump())

    def _work(self, request: JobRequest, stop_after: int | None) -> JobStatus:
        spec = MODELS[request.role]
        log = self.generation_log
        # Keep the timings of files made before this worker was killed and started again.
        metrics = self._read(request.metrics_key, {"gen_s": {}, "checks": {}})
        metrics["load_s"] = spec.estimated_startup_s
        gen_s: dict[str, float] = metrics["gen_s"]
        for item in request.items:
            if stop_after is not None and len(gen_s) >= stop_after:
                break
            if self.storage.exists(item.object_key):
                continue
            if item.source_key and not self.storage.exists(item.source_key):
                return JobStatus(state="failed", billed_s=spec.estimated_startup_s)
            self.storage.put(item.object_key, placeholder(request.role, item))
            gen_s[item.work_key] = spec.estimated_gen_s
            metrics["checks"][item.work_key] = {"fake": True}
            log.append(item.object_key)
            self._write(self.LOG, log)
            self._write(request.metrics_key, metrics)
        return JobStatus(
            state="completed" if stop_after is None else "preempted",
            billed_s=spec.estimated_startup_s + sum(gen_s.values()),
        )


def placeholder(role: Role, item: WorkItem) -> bytes:
    if role != "image":
        return f"FAKE {role} for {item.record_id}: {item.prompt}\n".encode()
    colour = tuple(bytes.fromhex(item.work_key[:6]))
    buffer = io.BytesIO()
    Image.new("RGB", (320, 184), colour).save(buffer, "PNG")
    return buffer.getvalue()
