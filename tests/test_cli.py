import json

import pytest
from conftest import CSV
from typer.testing import CliRunner

from vlog_factory.cli import app


def invoke(*args, code=0):
    result = CliRunner().invoke(app, [str(a) for a in args])
    assert result.exit_code == code, result.output
    return result.output


def test_hundred_record_fake_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert "100 valid scenes" in invoke("plan", "--csv", CSV)
    invoke("run", "--run-id", "demo", "--csv", CSV)
    bucket = tmp_path / "runs/demo/bucket/runs/demo"
    assert len(list((bucket / "traces").glob("*.json"))) == 100
    assert len(list((bucket / "assets").glob("*/video-*.mp4"))) >= 10
    manifest = json.loads((bucket / "manifest.json").read_text())
    invoke("resume", "--run-id", "demo", "--csv", CSV)
    assert len(json.loads((bucket / "manifest.json").read_text())["jobs"]) == len(manifest["jobs"])
    assert "Run demo" in invoke("status", "--run-id", "demo")


def test_clear_errors(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert "No run named" in invoke("resume", "--run-id", "nothing", "--csv", CSV, code=1)
    assert "lowercase" in invoke("status", "--run-id", "../x", code=1)
    assert "backend is" in invoke("run", "--run-id", "demo", "--backend", "aws", "--csv", CSV, code=1)


def test_paid_runs_ask_first(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("vlog_factory.cli.execute", lambda *a: pytest.fail("started without consent"))
    args = ("run", "--run-id", "demo", "--backend", "nebius", "--limit", 2, "--videos", 1, "--csv", CSV)
    assert "Start paid GPU Jobs, about $0.49" in invoke(*args, code=1)


def test_stages_fetch_and_cleanup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    invoke("run", "--run-id", "demo", "--limit", 3, "--videos", 1, "--stop-after", "image", "--csv", CSV)
    invoke("resume", "--run-id", "demo", "--csv", CSV)
    invoke("fetch", "--run-id", "demo")
    names = {path.suffix for path in (tmp_path / "runs/demo/files").iterdir()}
    assert names == {".png", ".mp3", ".mp4"}
    assert "No unfinished Jobs" in invoke("cleanup", "--run-id", "demo")


def test_editing_the_csv_does_not_block_a_resume(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    scenes = tmp_path / "data/vlog_scenes.csv"
    scenes.parent.mkdir()
    scenes.write_bytes(CSV.read_bytes())
    invoke("run", "--run-id", "demo", "--limit", 2, "--videos", 1, "--stop-after", "image")
    scenes.write_text(CSV.read_text().replace("coffee", "tea"))
    assert "2 done" in invoke("resume", "--run-id", "demo")
    assert "different scenes" in invoke("run", "--run-id", "demo", "--limit", 2, "--videos", 1, code=1)
