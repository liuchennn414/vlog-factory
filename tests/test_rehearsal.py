"""The paid Phase 2 commands, end to end, with an in-memory bucket and a fake Nebius SDK."""

import io
import json
from types import SimpleNamespace

import nebius_serverless as ns
import pytest
from botocore.exceptions import ClientError
from conftest import CSV, fake_llm
from PIL import Image
from typer.testing import CliRunner

from vlog_factory import cli
from vlog_factory.nebius import NebiusBackend
from vlog_factory.records import load_scenes
from vlog_factory.storage import S3Storage


class Bucket:
    def __init__(self):
        self.files = {}

    def put_object(self, Bucket, Key, Body):
        self.files[Key] = Body

    def get_object(self, Bucket, Key):
        if Key not in self.files:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
        return {"Body": io.BytesIO(self.files[Key])}

    def head_object(self, Bucket, Key):
        return {"ContentLength": len(self.get_object(Bucket, Key)["Body"].read())}


class FakeSDK:
    """Checks each spec with the real JobSpec, then plays the worker's part. Jobs need two polls."""

    JobSpec, TransportError = ns.JobSpec, ns.TransportError

    def __init__(self, bucket):
        self.bucket, self.made, self.polls, self.cancelled = bucket, {}, {}, []
        self.narration = {s.id: s.narration_text for s in load_scenes(CSV)}
        self.jobs = SimpleNamespace(get=self.get)

    def Job(self, spec):
        job = SimpleNamespace(id=None)

        def create(idempotency_key, quiet):
            job.id = self.made.setdefault(idempotency_key, f"aijob-{len(self.made) + 1}")
            self.polls[job.id] = [spec, 0]

        job.create = create
        job.dry_run = lambda server: {"region": "eu-north1", "server": {}}
        return job

    def get(self, job_id, quiet):
        spec, count = self.polls[job_id]
        self.polls[job_id][1] = count + 1
        status = {"state": "RUNNING"}
        if count:
            self.work(json.loads(self.bucket.files[spec.command[-1].removeprefix("/data/")]))
            status = {"state": "COMPLETED", "finished_at": "2027-01-05T10:05:00Z"}
        record = {"metadata": {"created_at": "2027-01-05T10:00:00Z"}, "status": status}
        return SimpleNamespace(record=record, cancel=lambda quiet: self.cancelled.append(job_id))

    def work(self, request):
        metrics = {"load_s": 30.0, "peak_vram_gb": 10.9, "gen_s": {}, "checks": {}}
        for item in request["items"]:
            settings, checks = item["settings"], {}
            if request["role"] == "image":
                buffer = io.BytesIO()
                Image.effect_noise((settings["width"], settings["height"]), 60).save(buffer, "PNG")
                data = buffer.getvalue()
            elif request["role"] == "speech":
                data = b"ID3 audio"
                checks = {"rms": 0.1, "duration_s": 7.0, "transcript": self.narration[item["record_id"]]}
            else:
                assert item["source_key"] in self.bucket.files, "the keyframe must already be in the bucket"
                data = b"\0\0\0 ftypisom moov"
                buffer = io.BytesIO()
                Image.new("RGB", (128, 72)).save(buffer, "PNG")
                still = buffer.getvalue()
                stills = {name: item["object_key"] + f"-{name}.png" for name in ("first", "middle", "last")}
                self.bucket.files.update(dict.fromkeys(stills.values(), still))
                checks = {"frames": settings["num_frames"], "stills": stills}
            self.bucket.files[item["object_key"]] = data
            metrics["gen_s"][item["work_key"]] = 4.0
            metrics["checks"][item["work_key"]] = checks
        self.bucket.files[request["metrics_key"]] = json.dumps(metrics).encode()


@pytest.fixture
def cloud(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BUCKET", "my-bucket")
    bucket = Bucket()
    sdk = FakeSDK(bucket)
    monkeypatch.setattr(cli, "S3Storage", lambda name: S3Storage(name, bucket))
    monkeypatch.setattr(cli, "NebiusBackend", lambda name, say: NebiusBackend(name, say=say, sdk=sdk))
    monkeypatch.setattr(cli, "connect", lambda name, needs_images=False: fake_llm())
    monkeypatch.setattr("vlog_factory.pipeline.time.sleep", lambda s: None)
    return sdk


def invoke(*args, answer=None):
    result = CliRunner().invoke(cli.app, [str(a) for a in args], input=answer)
    assert result.exit_code == 0, result.output
    return result.output


def test_phase_two_commands(cloud, tmp_path):
    csv = ("--csv", CSV)
    assert "Ready" in invoke("check") and not cloud.made
    start = ("run", "--run-id", "smoke", "--backend", "nebius", "--limit", 2, "--videos", 1)
    invoke(*start, "--stop-after", "image", *csv, answer="y\n")
    assert len(cloud.made) == 1
    invoke("resume", "--run-id", "smoke", "--stop-after", "speech", *csv)
    assert len(cloud.made) == 2
    output = invoke("resume", "--run-id", "smoke", *csv)
    assert len(cloud.made) == 3 and "2 done" in output and "aijob-3" in output
    assert "10.9" in invoke("status", "--run-id", "smoke")
    assert "8 files" in invoke("fetch", "--run-id", "smoke")
    invoke("resume", "--run-id", "smoke", *csv)
    assert len(cloud.made) == 3, "resuming a finished run must not start a Job"
    assert "No unfinished Jobs" in invoke("cleanup", "--run-id", "smoke")


def test_cleanup_cancels_a_running_job(cloud, monkeypatch):
    def stop(seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "connect", lambda name, needs_images=False: fake_llm())
    monkeypatch.setattr("vlog_factory.pipeline.time.sleep", stop)
    args = ["run", "--run-id", "smoke", "--backend", "nebius", "--limit", "2", "--yes", "--csv", str(CSV)]
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 1 and "may still be running" in result.output
    cloud.polls["aijob-1"][1] = 0
    assert "cancel requested" in invoke("cleanup", "--run-id", "smoke")
    assert cloud.cancelled == ["aijob-1"]


def test_no_free_machine_then_another_type(cloud, monkeypatch):
    args = ("--run-id", "smoke", "--csv", CSV)
    start = ("run", *args, "--backend", "nebius", "--limit", 2, "--videos", 1, "--yes")
    invoke(*start, "--stop-after", "speech")
    get = cloud.jobs.get

    def full(job_id, quiet):
        details = {"code": "NotEnoughResources", "message": "VM schedule timeout"}
        status = {"state": "ERROR", "state_details": details, "finished_at": "2027-01-05T10:30:00Z"}
        return SimpleNamespace(record={"metadata": {"created_at": "2027-01-05T10:00:00Z"}, "status": status})

    cloud.jobs.get = full
    resume = ["resume", "--run-id", "smoke"]
    result = CliRunner().invoke(cli.app, resume)
    assert result.exit_code == 1 and "cost nothing" in result.output and "--gpu" in result.output
    assert len(cloud.made) == 3
    cloud.jobs.get = get
    assert "2 done" in invoke(*resume, "--gpu", "l40s-amd", "--pricing", "on-demand")
    assert len(cloud.made) == 4, "only the video is made again"
    assert cloud.polls["aijob-4"][0].platform == "gpu-l40s-d"
