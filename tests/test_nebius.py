"""The Nebius backend, checked against the real SDK's validation but without any network call."""

import ast
import socket
from datetime import UTC, datetime
from types import SimpleNamespace

import nebius_serverless as ns
import pytest

from vlog_factory import nebius
from vlog_factory.config import MODELS, ROLES, RunConfig, usd_per_hour
from vlog_factory.jobs import JobRequest, WorkItem
from vlog_factory.nebius import WORKER_IMAGE, WORKERS, NebiusBackend, read_status


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a test tried to use the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)


def request(role, config=None):
    config = config or RunConfig()
    item = WorkItem(
        work_key="k", record_id="s", prompt="p", seed=1, settings={}, source_key=None, object_key="o"
    )
    return JobRequest(
        role=role,
        model=MODELS[role].model,
        revision=MODELS[role].revision,
        platform=config.platform,
        preset=config.preset(role),
        pricing="spot",
        request_key="runs/r/jobs/j/request.json",
        metrics_key="m",
        items=[item],
    )


@pytest.mark.parametrize("role", ROLES)
def test_job_spec_is_valid_and_complete(role):
    spec = NebiusBackend("my-bucket").job_spec(request(role), "vlog-test")
    assert spec.image == WORKER_IMAGE and spec.pricing == "spot"
    assert spec.volumes == ("s3://my-bucket:/data:rw",)
    assert spec.command[-1] == "/data/runs/r/jobs/j/request.json"
    command = ns.Job(spec).to_cli(project="project-x")
    assert f"/opt/vlog/{role}_worker.py" in command and "worker_common.py" in command


def test_worker_files_fit_the_injection_limit_and_parse_on_older_python():
    files = list(WORKERS.glob("*.py"))
    assert len(files) == 4
    for path in files:
        assert path.stat().st_size <= 64 * 1024
        ast.parse(path.read_text(), feature_version=(3, 10))


def record(state, code=None, started=True, finished=True):
    status = {"state": state, "state_details": {"code": code, "message": "why"} if code else None}
    if started:
        status["started_at"] = "2027-01-05T10:03:00Z"
    if finished:
        status["finished_at"] = "2027-01-05T10:10:00Z"
    return {"metadata": {"created_at": "2027-01-05T10:00:00Z"}, "status": status}


@pytest.mark.parametrize(
    "found, state, billed",
    [
        (record("RUNNING", finished=False), "running", 0),
        (record("COMPLETED"), "completed", 600),
        (record("ERROR", "Preempted"), "preempted", 600),
        (record("ERROR", "TimeoutExceeded"), "failed", 600),
        (record("FAILED"), "failed", 600),
        (record("CANCELLED"), "cancelled", 600),
        (record("ERROR", "NotEnoughResources", started=False), "no-capacity", 0),
        (record("ERROR", "Preempted", finished=False), "preempted", 1200),
    ],
)
def test_reading_nebius_states(found, state, billed):
    status = read_status(found, now=datetime(2027, 1, 5, 10, 20, tzinfo=UTC))
    assert (status.state, status.billed_s) == (state, billed)


def test_status_survives_network_blips_but_not_an_outage(monkeypatch):
    monkeypatch.setattr(nebius.time, "sleep", lambda s: None)
    failures = 3

    def get(job_id, quiet):
        nonlocal failures
        failures -= 1
        if failures >= 0:
            raise ns.errors.TransportError("offline")
        return SimpleNamespace(record=record("COMPLETED"))

    sdk = SimpleNamespace(TransportError=ns.TransportError, jobs=SimpleNamespace(get=get))
    said = []
    backend = NebiusBackend("b", sdk=sdk, say=said.append)
    assert backend.status("aijob-1").state == "completed" and said == ["aijob-1 completed"]
    failures = 99
    with pytest.raises(ns.TransportError):
        backend.status("aijob-1")


def test_prices_match_the_course_table():
    assert usd_per_hour("l40s", "1gpu-8vcpu-32gb", "on-demand") == pytest.approx(1.5484)
    assert usd_per_hour("l40s", "1gpu-8vcpu-32gb", "spot") == pytest.approx(0.75, abs=0.001)
    bigger = RunConfig(video_preset="1gpu-16vcpu-64gb")
    assert bigger.rate("video") > bigger.rate("image")


def test_other_machine_types():
    amd = RunConfig(gpu="l40s-amd", pricing="on-demand")
    spec = NebiusBackend("b").job_spec(request("video", amd), "vlog-test")
    assert (spec.platform, spec.preset) == ("gpu-l40s-d", "1gpu-16vcpu-96gb")
    assert amd.rate("video") == pytest.approx(1.8172)
    with pytest.raises(ValueError, match="no preset"):
        RunConfig(gpu="l40s-amd", video_preset="1gpu-16vcpu-64gb").rate("video")
    with pytest.raises(ValueError, match="on-demand"):
        RunConfig(gpu="h100").rate("video")
