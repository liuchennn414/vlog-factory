"""Shared by the three GPU workers. Runs inside the course worker image, not on your computer.

    python /opt/vlog/image_worker.py /data/runs/<run>/jobs/<job>/request.json

/data is the bucket. Keys in the request are paths under it.
"""

import gc
import json
import platform
import shutil
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def log(message):
    print(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {message}", flush=True)  # noqa: UP017


@contextmanager
def staged(destination):
    """Write to local disk, then copy. The bucket mount can't seek, which MP3 and MP4 writers need."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / destination.name
        yield path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)


def write_json(path, value):
    with staged(path) as temporary:
        temporary.write_text(json.dumps(value, indent=1))


def device():
    """The GPU. VLOG_ALLOW_CPU=1 is only for testing a small model on a laptop."""
    import os

    import torch

    if torch.cuda.is_available():
        return "cuda"
    if os.getenv("VLOG_ALLOW_CPU") == "1":
        return "cpu"
    raise RuntimeError("No GPU is visible in this container.")


def gpu_info():
    import torch

    if not torch.cuda.is_available():
        return {"gpu": None, "peak_vram_gb": None}
    return {
        "gpu": torch.cuda.get_device_name(0),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }


def free_memory():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def versions(*packages):
    found = {"python": platform.python_version()}
    for name in packages:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = None
    return found


def run(load, generate, packages=(), root=Path("/data"), request_path=None, info=gpu_info):
    """Load the model once, then make every item that isn't in the bucket yet.

    load(request) -> model. generate(model, item, destination, root) -> dict of extra checks.
    """
    request = json.loads(Path(request_path or sys.argv[1]).read_text())
    metrics_path = root / request["metrics_key"]
    # Keep the timings of files made before this worker was restarted.
    metrics = json.loads(metrics_path.read_text()) if metrics_path.is_file() else {}
    metrics.setdefault("gen_s", {})
    metrics.setdefault("checks", {})

    def finished(item):
        path = root / item["object_key"]
        return path.is_file() and path.stat().st_size > 0

    todo = [item for item in request["items"] if not finished(item)]
    log(f"{request['role']}: {len(todo)} to make, {len(request['items']) - len(todo)} already done")
    if not todo:
        write_json(metrics_path, {"load_s": 0.0, **metrics})
        return

    metrics["versions"] = versions("torch", "diffusers", "transformers", *packages)
    start = time.monotonic()
    model = load(request)
    metrics["load_s"] = round(time.monotonic() - start, 2)
    log(f"model loaded in {metrics['load_s']} s")
    for number, item in enumerate(todo, 1):
        destination = root / item["object_key"]
        start = time.monotonic()
        # The file is staged, so it reaches the bucket only after its timing and checks are saved.
        with staged(destination) as temporary:
            checks = generate(model, item, temporary, root) or {}
            key = item["work_key"]
            metrics["gen_s"][key] = round(time.monotonic() - start, 3)
            metrics["checks"][key] = checks
            write_json(metrics_path, {**metrics, **info()})
        log(f"{number}/{len(todo)} {item['record_id']} in {metrics['gen_s'][key]} s")
