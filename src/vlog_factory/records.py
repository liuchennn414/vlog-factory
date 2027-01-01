"""Read and validate the scene CSV, and choose which scenes get a video."""

import csv
import random
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class Scene(BaseModel):
    """One vlog moment: one row of the CSV."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    # IDs become object-storage paths, so only safe characters are allowed.
    id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    day_id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    scene_name: str = Field(min_length=1)
    time_of_day: str = Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    location: str = Field(min_length=1)
    activity: str = Field(min_length=1)
    character_description: str = Field(min_length=1)
    visual_style: str = Field(min_length=1)
    narration_text: str = Field(min_length=1)


def load_scenes(path: Path, limit: int | None = None) -> list[Scene]:
    with path.open(newline="", encoding="utf-8") as stream:
        scenes = [Scene.model_validate(row) for row in csv.DictReader(stream)]
    if not scenes:
        raise ValueError(f"{path} has no scenes.")
    repeated = [scene_id for scene_id, n in Counter(s.id for s in scenes).items() if n > 1]
    if repeated:
        raise ValueError(f"Scene IDs must be unique. Repeated: {', '.join(repeated)}")
    return scenes[:limit] if limit else scenes


def video_order(scene_ids: list[str], seed: int) -> list[str]:
    """Every scene in a fixed shuffled order.

    The first N are the video sample. If one is rejected, the next scene takes its place.
    """
    return random.Random(seed).sample(scene_ids, len(scene_ids))
