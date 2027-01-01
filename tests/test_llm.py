"""The planner and the vision judge, and the real HTTP path against a small local server."""

import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from conftest import CSV, FAULT, GOOD, fake_llm
from PIL import Image
from pydantic_ai import BinaryContent

from vlog_factory import llm
from vlog_factory.judge import VisionJudge
from vlog_factory.manifest import Attempt
from vlog_factory.planner import LLMPlanner, TemplatePlanner
from vlog_factory.records import load_scenes
from vlog_factory.storage import LocalStorage

SCENE = load_scenes(CSV)[0]


def picture(size=(1280, 736)):
    buffer = io.BytesIO()
    Image.effect_noise(size, 60).save(buffer, "PNG")
    return buffer.getvalue()


def attempt(**fields):
    base = {"number": 1, "work_key": "k", "prompt": "p", "seed": 1, "model": "m", "revision": "r"}
    return Attempt(**base, object_key="o", **fields)


SIZE = {"width": 1280, "height": 736}


def test_planner_adds_details_but_never_changes_pip():
    plan = LLMPlanner(fake_llm()).plan(SCENE)
    assert SCENE.character_description in plan.image_prompt and GOOD["pose"] in plan.image_prompt
    assert GOOD["motion"] in plan.motion_prompt and GOOD["motion"] not in plan.image_prompt
    assert plan.llm_usd > 0 and plan.planner == "fake/model planner-v1"


def test_planner_falls_back_to_the_template_and_still_counts_the_cost():
    plan = LLMPlanner(fake_llm(lambda *a: {"pose": ""})).plan(SCENE)
    assert plan.image_prompt == TemplatePlanner().plan(SCENE).image_prompt
    assert "failed" in plan.planner and plan.llm_usd > 0


def test_planner_gets_a_second_chance():
    plan = LLMPlanner(fake_llm(lambda text, call: {"pose": ""} if call == 1 else {})).plan(SCENE)
    assert GOOD["pose"] in plan.image_prompt


def test_image_judge(tmp_path):
    calls = []
    good = VisionJudge(fake_llm(calls=calls), LocalStorage(tmp_path))
    verdict = good.review("image", SCENE, attempt(settings=SIZE), picture())
    assert verdict.passed and verdict.usd > 0 and verdict.judge == "fake/model judge-image-v1"
    sent = [p for p in calls[0][0].parts[-1].content if isinstance(p, BinaryContent)]
    assert len(sent) == 1 and Image.open(io.BytesIO(sent[0].data)).width == 1024

    bad = VisionJudge(fake_llm(lambda *a: FAULT), LocalStorage(tmp_path))
    verdict = bad.review("image", SCENE, attempt(settings=SIZE), picture())
    assert not verdict.passed and verdict.fix == "Show one tail."
    assert verdict.reasons == ["sound_body: two tails"]


def test_a_broken_file_is_rejected_without_paying_for_the_model(tmp_path):
    calls = []
    judge = VisionJudge(fake_llm(calls=calls), LocalStorage(tmp_path))
    assert not judge.review("image", SCENE, attempt(settings=SIZE), b"broken").passed and not calls


def test_a_judge_without_a_usable_answer_never_accepts(tmp_path):
    judge = VisionJudge(fake_llm(lambda *a: {"clean": False}), LocalStorage(tmp_path))
    with pytest.raises(llm.BadAnswer) as caught:
        judge.review("image", SCENE, attempt(settings=SIZE), picture())
    assert caught.value.usd > 0


@pytest.mark.parametrize("names", [("first", "middle", "last"), ("first", "early", "middle", "late", "last")])
def test_video_judge_sees_the_frames_in_order(tmp_path, names):
    calls, storage = [], LocalStorage(tmp_path)
    for name in names:
        storage.put(f"{name}.png", picture((1280, 704)))
    checks = {"frames": 121, "stills": {name: f"{name}.png" for name in reversed(names)}}
    judge = VisionJudge(fake_llm(calls=calls), storage)
    mp4 = b"\0\0\0 ftypisom....moov"
    assert judge.review("video", SCENE, attempt(settings={"num_frames": 121}, checks=checks), mp4).passed
    content = calls[0][0].parts[-1].content
    assert [p for p in content if isinstance(p, str)][1:] == [f"Frame: {name}" for name in names]


@pytest.fixture
def server(monkeypatch):
    """Speaks just enough of the chat completions API for the real client."""
    seen = []
    catalog = [
        {
            "id": "see",
            "pricing": {"prompt": "0.0000001", "completion": "0.0000003"},
            "architecture": {"modality": "text+image->text"},
        },
        {
            "id": "blind",
            "pricing": {"prompt": "0.1", "completion": "0.1"},
            "architecture": {"modality": "text->text"},
        },
        {"id": "unpriced"},
    ]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, status, body):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            good = self.headers["Authorization"] == "Bearer secret"
            self.send(200 if good else 401, {"data": catalog})

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(request)
            if len(seen) == 1:
                return self.send(529, {"error": {"message": "System is overloaded"}})
            fields = ("pose", "background", "motion")
            if "check one picture" in json.dumps(request):
                fields = ("seen", "problems", "fix", "right_character", "right_clothes", "right_activity")
                fields += ("right_place", "clean", "sound_body")
            message = {"role": "assistant", "content": json.dumps({name: GOOD[name] for name in fields})}
            self.send(
                200,
                {
                    "id": "1",
                    "object": "chat.completion",
                    "created": 1,
                    "model": request["model"],
                    "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                    "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100},
                },
            )

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    monkeypatch.setenv("LLM_BASE_URL", f"http://127.0.0.1:{http.server_port}/v1/")
    monkeypatch.setenv("NEBIUS_API_KEY", "secret")
    llm._catalog.cache_clear()
    yield seen
    http.shutdown()
    llm._catalog.cache_clear()


def test_the_real_client_retries_when_busy_and_counts_the_cost(server, tmp_path):
    model = llm.connect("see", needs_images=True)
    plan = LLMPlanner(model).plan(SCENE)
    assert GOOD["pose"] in plan.image_prompt and plan.llm_usd == pytest.approx(0.00013)
    assert len(server) == 2, "the overloaded answer was retried"
    assert (
        VisionJudge(model, LocalStorage(tmp_path))
        .review("image", SCENE, attempt(settings=SIZE), picture())
        .passed
    )
    assert "data:image/jpeg;base64," in json.dumps(server[-1])


def test_connection_problems_are_explained_before_a_run_starts(server, monkeypatch):
    for name, problem in [
        ("gone", "not available"),
        ("blind", "can't read images"),
        ("unpriced", "no price"),
    ]:
        with pytest.raises(ValueError, match=problem):
            llm.connect(name, needs_images=True)
    monkeypatch.setenv("NEBIUS_API_KEY", "wrong")
    with pytest.raises(ValueError, match="refused"):
        llm.connect("see")
    monkeypatch.setenv("NEBIUS_API_KEY", "")
    with pytest.raises(ValueError, match="NEBIUS_API_KEY"):
        llm.connect("see")
