import json
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from vlog_factory.config import RunConfig
from vlog_factory.jobs import FakeBackend
from vlog_factory.judge import FakeJudge, ImageAnswers, Verdict, VideoAnswers
from vlog_factory.llm import LLM
from vlog_factory.manifest import ManifestStore
from vlog_factory.pipeline import Pipeline
from vlog_factory.planner import TemplatePlanner
from vlog_factory.records import load_scenes
from vlog_factory.storage import LocalStorage
from vlog_factory.tracing import EventLog

SMALL_JOBS = {"image": 5, "speech": 10, "video": 2}  # several Jobs per stage with 10 scenes
CSV = Path(__file__).parents[1] / "data" / "vlog_scenes.csv"


class ScriptedJudge:
    """Rejects exactly the (role, scene, attempt) triples it is given, and records every call."""

    def __init__(self, reject=()):
        self.reject = set(reject)
        self.calls = []

    def review(self, role, scene, attempt, data):
        assert data
        key = (role, scene.id, attempt.number)
        self.calls.append(key)
        if key in self.reject:
            return Verdict(passed=False, reasons=["scripted"], fix="Show the tail.", usd=0.001)
        return Verdict(passed=True, usd=0.001)


@pytest.fixture
def make(tmp_path):
    """Build a pipeline over the same folder each time, as a restarted process would."""

    def build(folder="a", limit=10, judge=None, interrupt=None, checkpoint=lambda name: None, **config):
        root = tmp_path / folder
        storage = LocalStorage(root / "bucket")
        return Pipeline(
            "test-run",
            load_scenes(CSV, limit),
            RunConfig(**{"video_count": 3, "items_per_job": SMALL_JOBS, **config}),
            storage=storage,
            store=ManifestStore(root, storage, "test-run"),
            backend=FakeBackend(storage, interrupt),
            planner=TemplatePlanner(),
            judge=judge or FakeJudge(0),
            events=EventLog(root / "events.jsonl"),
            poll_s=0,
            checkpoint=checkpoint,
        )

    return build


GOOD = {
    "pose": "Pip holds the mug with both paws",
    "background": "A kettle, a fruit bowl and a window",
    "motion": "Steam rises from the mug",
    "seen": "Pip, one tail",
    "problems": [],
    "fix": "",
    **dict.fromkeys((*ImageAnswers.model_fields, *VideoAnswers.model_fields), True),
} | {"seen": "Pip, one tail", "problems": [], "fix": ""}
FAULT = {"sound_body": False, "problems": ["two tails"], "fix": "Show one tail."}


def fake_llm(changes=lambda instructions, call: {}, calls=None):
    """Plans and judges like a real model. changes(instructions, call number) alters its answers."""
    calls = calls if calls is not None else []

    def answer(messages, info):
        calls.append(messages)
        text = info.instructions
        fields = ("pose", "background", "motion")
        if "check one picture" in text:
            fields = ImageAnswers.model_fields
        elif "five-second animated clip" in text:
            fields = VideoAnswers.model_fields
        values = {name: GOOD[name] for name in fields}
        return ModelResponse(parts=[TextPart(json.dumps(values | changes(text, len(calls))))])

    return LLM("fake/model", FunctionModel(answer), 1e-7, 3e-7)
