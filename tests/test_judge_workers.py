import io
import json
import random
import sys

import pytest
from conftest import CSV
from PIL import Image

from vlog_factory.judge import TechnicalJudge, word_error_rate
from vlog_factory.manifest import Attempt
from vlog_factory.nebius import WORKERS
from vlog_factory.records import load_scenes

SCENE = load_scenes(CSV)[0]
FIXED = {"number": 1, "work_key": "k", "prompt": "p", "seed": 1, "model": "m", "revision": "r"}


def review(role, data, settings=None, checks=None):
    attempt = Attempt(**FIXED, object_key="o", settings=settings or {}, checks=checks or {})
    return TechnicalJudge().review(role, SCENE, attempt, data).reasons


def png(size=(64, 32), blank=False):
    noise = bytes(size[0] * size[1]) if blank else random.Random(1).randbytes(size[0] * size[1])
    buffer = io.BytesIO()
    Image.frombytes("L", size, noise).save(buffer, "PNG")
    return buffer.getvalue()


def test_image_checks():
    size = {"width": 64, "height": 32}
    assert review("image", png(), size) == []
    assert "blank" in review("image", png(blank=True), size)[0]
    assert "wrong size" in review("image", png((32, 32)), size)[0]
    assert "not a readable" in review("image", png()[:200], size)[0]


def test_speech_checks():
    good = {"rms": 0.05, "duration_s": 6.0, "transcript": SCENE.narration_text.upper()}
    assert review("speech", b"ID3...", checks=good) == []
    for change, problem in [
        ({"rms": 0.0}, "silent"),
        ({"duration_s": 1.0}, "length"),
        ({"transcript": "Hello."}, "words differ"),
    ]:
        assert problem in review("speech", b"ID3...", checks=good | change)[0]
    assert review("speech", b"RIFF", checks=good) == ["not an MP3 file"]
    assert "no audio checks" in review("speech", b"ID3...")[0]


def test_video_checks():
    mp4 = b"\0\0\0 ftypisom....moov"
    assert review("video", mp4, {"num_frames": 121}, {"frames": 121}) == []
    assert len(review("video", mp4[:14], {"num_frames": 121}, {"frames": 9})) == 2


def test_word_error_rate():
    assert word_error_rate("One, two, three, splash!", "1, 2, 3 splash") == 0
    assert word_error_rate("a b c d", "a x c") == 0.5


@pytest.fixture
def common(monkeypatch):
    monkeypatch.syspath_prepend(str(WORKERS))
    import worker_common

    yield worker_common
    sys.modules.pop("worker_common")


def test_worker_resumes_and_keeps_earlier_timings(common, tmp_path):
    items = [{"work_key": f"k{n}", "record_id": f"s{n}", "object_key": f"out/{n}.txt"} for n in range(3)]
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"role": "image", "metrics_key": "m.json", "items": items}))
    loads, made = [], []

    def generate(model, item, destination, root):
        if item["work_key"] == "k1" and len(loads) == 1:
            raise RuntimeError("killed")
        made.append(item["work_key"])
        destination.write_text("x")
        return {"n": item["work_key"]}

    def go():
        common.run(loads.append, generate, root=tmp_path, request_path=request, info=dict)

    with pytest.raises(RuntimeError):
        go()
    assert not (tmp_path / "out/1.txt").exists()
    go()
    go()
    metrics = json.loads((tmp_path / "m.json").read_text())
    assert made == ["k0", "k1", "k2"] and len(loads) == 2, "a finished Job must not load the model again"
    assert set(metrics["gen_s"]) == set(metrics["checks"]) == {"k0", "k1", "k2"}


def framed(size, top, bottom, sky=150):
    image = Image.new("RGB", size, (sky, 120, 90))
    image.paste((0, 0, 0), (0, 0, size[0], top))
    image.paste((0, 0, 0), (0, size[1] - bottom, size[0], size[1]))
    return image


def test_black_bars_are_removed_but_dark_scenes_are_kept(common):
    import image_worker

    fixed, checks = image_worker.remove_bars(framed((1280, 736), 48, 52))
    assert fixed.size == (1280, 736) and checks == {"bars_removed": [49, 53]}
    assert min(fixed.getpixel((640, y))[0] for y in (0, 735)) > 100
    for untouched in (
        framed((1280, 736), 0, 0),
        framed((1280, 736), 300, 0),
        Image.new("RGB", (1280, 736), (9, 9, 20)),
    ):
        assert image_worker.remove_bars(untouched)[1] == {"bars_removed": [0, 0]}
