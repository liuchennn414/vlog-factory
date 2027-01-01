"""The agent: what the tools refuse, and full runs with the scripted model."""

import json

import pytest
from conftest import CSV, FAULT, fake_llm
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel
from test_cli import invoke as command
from test_rehearsal import cloud, invoke  # noqa: F401

from vlog_factory import cli
from vlog_factory.agent import Operator, run_agent, scripted_model
from vlog_factory.jobs import JobStatus
from vlog_factory.llm import LLM


def test_stages_go_in_order_and_need_approval_once(make):
    asked = []

    def approve(stage, usd):
        asked.append((stage, usd > 0))
        return True

    operator = Operator(make(), approve)
    assert "Finish the image stage first" in operator.submit_media_jobs("video")["refused"]
    assert "refused" in operator.resume_run() and not asked
    assert operator.submit_media_jobs("image")["unfinished_stages"] == ["speech", "video"]
    assert "already finished" in operator.submit_media_jobs("image")["refused"]
    operator.submit_media_jobs("speech")
    done = operator.submit_media_jobs("video")
    assert done["unfinished_stages"] == [] and done["assets"]["video"]["accepted"] == 3
    assert asked == [("image", True), ("speech", True), ("video", True)]


def test_a_refused_stage_starts_nothing(make):
    pipeline = make()
    answer = Operator(pipeline, lambda *a: False).submit_media_jobs("image")
    assert answer["not_approved"] == "image" and "paused" in answer and not pipeline.manifest.jobs


def test_the_agent_cannot_repeat_a_broken_job(make):
    pipeline = make()
    pipeline.backend._work = lambda *a: JobStatus(state="failed", billed_s=60, detail="out of memory")
    operator = Operator(pipeline, lambda *a: True)
    assert "out of memory" in operator.submit_media_jobs("image")["paused"]
    jobs = len(pipeline.manifest.jobs)
    operator.resume_run()
    operator.submit_media_jobs("image")
    assert len(pipeline.manifest.jobs) == jobs


def test_the_agent_cannot_pass_the_budget(make):
    pipeline = make(gpu_budget_usd=0.1)
    assert "Budget stop" in run_agent(pipeline, scripted_model(), lambda *a: True)
    assert not pipeline.manifest.jobs


def test_an_agent_that_goes_round_in_circles_is_stopped(make):
    loop = FunctionModel(lambda m, i: ModelResponse(parts=[ToolCallPart("get_run_summary", {})]))
    with pytest.raises(Exception, match="request_limit"):
        run_agent(make(), loop, lambda *a: True)


def test_free_demo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = ("agent", "--run-id", "demo", "--csv", CSV, "--limit", 5, "--videos", 1)
    assert "5 image, 5 speech, 1 video" in command(*args)
    jobs = json.loads((tmp_path / "runs/demo/manifest.json").read_text())["jobs"]
    command(*args)
    assert json.loads((tmp_path / "runs/demo/manifest.json").read_text())["jobs"] == jobs


PILOT = ("agent", "--run-id", "pilot", "--backend", "nebius", "--limit", 3, "--videos", 1, "--csv", CSV)


@pytest.fixture
def brain(monkeypatch):
    """One model that plans, judges and runs the agent. It rejects the first image it sees."""
    judged = []

    def changes(text, call):
        if "check one picture" in text:
            judged.append(call)
            return FAULT if len(judged) == 1 else {}
        return {}

    helper, script = fake_llm(changes), scripted_model()

    def act(messages, info):
        return (script if info.function_tools else helper.model).function(messages, info)

    llm = LLM("fake/model", FunctionModel(act), 1e-7, 3e-7)
    monkeypatch.setattr(cli, "connect", lambda name, needs_images=False: llm)


def test_pilot_with_waiting_jobs_a_retry_and_approvals(cloud, brain, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr("vlog_factory.agent.MAX_WAIT_MINUTES", 0)
    output = invoke(*PILOT, answer="y\ny\ny\n")
    assert output.count("before any retries?") == 3 and "Finished" in output
    assert len(cloud.made) == 4, "image, image retry, speech, video"
    manifest = json.loads((tmp_path / "runs/pilot/manifest.json").read_text())
    first, second = manifest["records"]["scene-001"]["assets"]["image"]
    assert first["state"] == "rejected" and "Correction: Show one tail." in second["prompt"]
    assert manifest["agent_usd"] > 0 and "LLM cost" in output
    trace = json.loads(cloud.bucket.files["runs/pilot/traces/scene-001.json"])
    assert trace["attempts"][0]["answers"]["problems"] == ["two tails"] and trace["llm_usd"] > 0


def test_say_no_look_then_continue(cloud, brain, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr("vlog_factory.agent.MAX_WAIT_MINUTES", 0)
    output = invoke(*PILOT, answer="y\nn\n")
    assert "not finished" in output and len(cloud.made) == 2
    assert len(list((tmp_path / "runs/pilot/files").glob("*image*.png"))) == 4
    assert "Finished" in invoke(*PILOT, answer="y\ny\n")
    assert len(cloud.made) == 4, "nothing was made twice"


def test_judge_command_changes_nothing(cloud, brain, tmp_path):  # noqa: F811
    start = (
        "run",
        "--run-id",
        "old",
        "--backend",
        "nebius",
        "--limit",
        2,
        "--videos",
        1,
        "--no-llm",
        "--yes",
    )
    invoke(*start, "--csv", CSV)
    before = (tmp_path / "runs/old/manifest.json").read_bytes()
    jobs = len(cloud.made)
    output = invoke("judge", "--run-id", "old")
    assert "two" in output and "reject" in output and output.count("accept") == 2
    assert (tmp_path / "runs/old/manifest.json").read_bytes() == before and len(cloud.made) == jobs


def test_text_only_reply_is_not_mistaken_for_success(cloud, monkeypatch):  # noqa: F811
    lazy = FunctionModel(lambda m, i: ModelResponse(parts=[TextPart("All done!")]))
    monkeypatch.setattr(cli, "run_agent", lambda p, m, a, c: run_agent(p, lazy, a, c))
    output = invoke(*PILOT)
    assert "not finished" in output and not cloud.made
