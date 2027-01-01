"""Turn a scene into generation prompts. Narration always stays exactly as written in the CSV."""

from typing import Annotated, Protocol

from pydantic import BaseModel, Field

from vlog_factory.llm import LLM, BadAnswer, prompt
from vlog_factory.manifest import Plan
from vlog_factory.records import Scene


class Planner(Protocol):
    def plan(self, scene: Scene) -> Plan: ...


def light(time_of_day: str) -> str:
    """Describe the light in words: an image model may draw "07:00" as a clock or as text."""
    hour = int(time_of_day[:2])
    if hour < 9:
        return "in soft early-morning light"
    if hour < 16:
        return "in clear daylight"
    if hour < 19:
        return "in golden late-afternoon light"
    return "at night, with warm lamps and glowing city windows"


# Short, because the image model reads about 300 tokens and the fixed text needs most of them.
Detail = Annotated[str, Field(min_length=10, max_length=240)]


class SceneDetails(BaseModel):
    """What the planner model may add. Everything about how Pip looks stays fixed."""

    pose: Detail
    background: Detail
    motion: Detail


def sentence(text: str) -> str:
    return f"{text.strip().rstrip('.')}. "


def build(scene: Scene, details: SceneDetails | None, planner: str, usd: float = 0.0) -> Plan:
    pose = sentence(details.pose) if details else ""
    background = sentence(details.background) if details else ""
    motion = sentence(details.motion) if details else ""
    return Plan(
        image_prompt=(
            f"{scene.visual_style}. {scene.character_description}. {scene.activity}. {pose}"
            f"The setting is clearly visible and fills the whole picture from edge to edge: "
            f"{scene.location}, {light(scene.time_of_day)}. {background}"
            "Medium-wide shot, natural human-like pose, objects resting naturally in place. "
            "Plain signs and screens, no lettering, captions, logos or watermark."
        ),
        motion_prompt=(
            f"{scene.visual_style}. {scene.activity}. {motion}Only small, calm movements: soft "
            "breathing, a blink, a slight smile, a little movement of the paws. Everyone stays in the "
            "same place and keeps facing the same way, with the face in view and the same body and "
            "clothes throughout. The camera is still."
        ),
        planner=planner,
        llm_usd=usd,
    )


class TemplatePlanner:
    """Fixed prompt templates: no LLM, no cost, same output every time."""

    def plan(self, scene: Scene) -> Plan:
        return build(scene, None, "template-v4")


class LLMPlanner:
    """A model adds pose, background and motion. The template is the fallback if it can't."""

    version = "planner-v1"

    def __init__(self, llm: LLM) -> None:
        self.llm = llm

    def plan(self, scene: Scene) -> Plan:
        facts = {"id", "day_id", "narration_text"}
        brief = "\n".join(f"{name}: {value}" for name, value in scene.model_dump(exclude=facts).items())
        try:
            details, usd = self.llm.ask(prompt(self.version), [brief], SceneDetails)
        except BadAnswer as error:
            return build(scene, None, "template-v4 (the planner model failed)", error.usd)
        return build(scene, details, f"{self.llm.name} {self.version}", usd)
