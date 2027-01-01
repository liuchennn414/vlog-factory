import csv

import pytest
from botocore.exceptions import ClientError
from conftest import CSV
from pydantic import ValidationError

from vlog_factory.records import load_scenes, video_order
from vlog_factory.storage import LocalStorage, S3Storage


def test_dataset_is_ten_days_of_ten_scenes():
    scenes = load_scenes(CSV)
    days = {}
    for scene in scenes:
        days.setdefault(scene.day_id, []).append(scene.time_of_day)
    assert len(days) == 10 and all(len(times) == 10 for times in days.values())
    assert all(times == sorted(times) for times in days.values())
    # Pip always looks the same. Only the clothes change.
    looks = {s.character_description.partition(", wearing ")[::2] for s in scenes}
    assert len({body for body, _ in looks}) == 1 and all(clothes for _, clothes in looks)
    assert len({s.visual_style for s in scenes}) == 1


@pytest.mark.parametrize("field, value", [("id", "../x"), ("narration_text", "  "), ("time_of_day", "25:00")])
def test_bad_rows_are_rejected(tmp_path, field, value):
    rows = list(csv.DictReader(CSV.open()))[:2]
    rows[1][field] = value
    write(tmp_path / "bad.csv", rows)
    with pytest.raises(ValidationError):
        load_scenes(tmp_path / "bad.csv")


def test_repeated_ids_are_rejected(tmp_path):
    rows = list(csv.DictReader(CSV.open()))[:1] * 2
    write(tmp_path / "bad.csv", rows)
    with pytest.raises(ValueError, match="unique"):
        load_scenes(tmp_path / "bad.csv")


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_video_order_is_repeatable():
    ids = [s.id for s in load_scenes(CSV)]
    assert video_order(ids, 42) == video_order(ids, 42) != video_order(ids, 43)
    assert sorted(video_order(ids, 42)) == ids


def test_local_storage(tmp_path):
    storage = LocalStorage(tmp_path)
    assert storage.get("a/b") is None and not storage.exists("a/b")
    storage.put("a/b", b"")
    assert not storage.exists("a/b"), "an empty file is an interrupted write"
    storage.put("a/b", b"x")
    assert storage.exists("a/b") and storage.get("a/b") == b"x"
    with pytest.raises(ValueError):
        storage.put("../outside", b"x")


class S3Client:
    def __init__(self, code):
        self.code = code

    def _fail(self, **kwargs):
        raise ClientError({"Error": {"Code": self.code}}, "op")

    get_object = head_object = _fail


def test_s3_missing_object_is_not_an_error_but_denied_access_is():
    missing = S3Storage("bucket", S3Client("404"))
    assert missing.get("k") is None and not missing.exists("k")
    denied = S3Storage("bucket", S3Client("AccessDenied"))
    for call in (denied.get, denied.exists):
        with pytest.raises(ClientError):
            call("k")
    with pytest.raises(ValueError):
        S3Storage("s3://bucket", S3Client("404"))


def test_s3_region_comes_from_the_endpoint(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "x")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "x")
    monkeypatch.setenv("S3_ENDPOINT_URL", "https://storage.eu-west1.nebius.cloud")
    assert S3Storage("bucket").client.meta.region_name == "eu-west1"
