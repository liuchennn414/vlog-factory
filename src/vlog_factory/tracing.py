"""An event log as the run happens, and one trace per record built from the saved state."""

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from vlog_factory.manifest import Manifest


class EventLog:
    def __init__(self, path: Path, say: Callable[[str], None] | None = None) -> None:
        """say, if given, also shows each event as it happens."""
        self.path = path
        self.say = say
        path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, event: str, **fields: Any) -> None:
        line = json.dumps({"at": datetime.now(UTC).isoformat(), "event": event, **fields})
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
        if self.say:
            self.say(" ".join([event, *(f"{key}={value}" for key, value in fields.items())]))


def build_traces(manifest: Manifest) -> dict[str, dict[str, Any]]:
    """Explain each record's cost and time. GPU costs add up to the run's total.

    A Job's generation time is charged to the asset it made. The rest of the Job (VM start, model
    load, lost work) is overhead, shared equally by the assets the Job was asked for.
    """
    attempts = {
        attempt.work_key: (record_id, role, attempt)
        for record_id, record in manifest.records.items()
        for role, tries in record.assets.items()
        for attempt in tries
    }
    jobs: dict[str, list[dict[str, Any]]] = {key: [] for key in attempts}
    for job in manifest.jobs.values():
        if job.state != "ended":
            continue
        made = {k: attempts[k][2].gen_s or 0.0 for k in job.work_keys if attempts[k][2].job_key == job.key}
        overhead_s = max(0.0, job.billed_s - sum(made.values())) / len(job.work_keys)
        rate = job.usd / job.billed_s if job.billed_s else 0.0
        for key in job.work_keys:
            jobs[key].append(
                {
                    "job_id": job.job_id,
                    "outcome": job.outcome,
                    "generation_s": made.get(key, 0.0),
                    "overhead_share_s": round(overhead_s, 3),
                    "usd": (made.get(key, 0.0) + overhead_s) * rate,
                }
            )

    traces: dict[str, dict[str, Any]] = {}
    for record_id, record in manifest.records.items():
        traces[record_id] = {
            "record_id": record_id,
            "run_id": manifest.run_id,
            "status": record_status(manifest, record_id),
            "plan": record.plan.model_dump() if record.plan else None,
            "gpu_usd": 0.0,
            "llm_usd": record.plan.llm_usd if record.plan else 0.0,
            "attempts": [],
        }
    for key, (record_id, role, attempt) in attempts.items():
        trace = traces[record_id]
        trace["attempts"].append({"role": role, **attempt.model_dump(), "jobs": jobs[key]})
        trace["gpu_usd"] += sum(job["usd"] for job in jobs[key])
        trace["llm_usd"] += attempt.judge_usd
    return traces


def record_status(manifest: Manifest, record_id: str) -> str:
    """done: every asset this record needs was accepted. rejected: one ran out of retries."""
    record = manifest.records[record_id]
    roles = ["image", "speech", *(["video"] if record.assets.get("video") else [])]
    if any(record.rejected(role, manifest.config.max_retries) for role in roles):
        return "rejected"
    return "done" if all(record.accepted(role) for role in roles) else "in_progress"
