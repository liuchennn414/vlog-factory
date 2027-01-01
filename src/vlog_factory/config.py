"""Pinned models, GPU placement, prices and run limits."""

import math
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Role = Literal["image", "speech", "video"]
Pricing = Literal["spot", "on-demand"]
Gpu = Literal["l40s", "l40s-amd", "h100"]
ROLES: tuple[Role, ...] = ("image", "speech", "video")


class ModelSpec(BaseModel):
    """One pinned GPU model. Everything here is part of a work key, except the estimates."""

    model_config = ConfigDict(frozen=True)

    model: str
    revision: str
    settings: dict[str, int | float | str]
    extension: str
    # Measured in our own runs on 1 January 2027, including the wait for a machine. Used only to
    # estimate cost before a Job has run.
    estimated_startup_s: float
    estimated_gen_s: float


SANA_NEGATIVE = (
    "black bars, letterbox, border, text, lettering, watermark, logo, second tail, extra limbs, deformed"
)
# Wan's own default negative prompt (wan/configs/shared_config.py), then the faults we have seen.
WAN_NEGATIVE = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
    "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，"
    "形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走, "
    "turning away from the camera, back of the head, black hair, detached nose, second tail, morphing"
)

MODELS: dict[Role, ModelSpec] = {
    "image": ModelSpec(
        model="Efficient-Large-Model/Sana_1600M_1024px_diffusers",
        revision="ac0da2ff55fbe434795be0dce883042e4d49e2fc",
        # Landscape, so the video's 1280x704 crop keeps the whole scene. Multiples of 32.
        settings={
            "width": 1280,
            "height": 736,
            "num_inference_steps": 20,
            "guidance_scale": 4.5,
            "negative_prompt": SANA_NEGATIVE,
        },
        extension="png",
        estimated_startup_s=1000,
        estimated_gen_s=2,
    ),
    "speech": ModelSpec(
        model="hexgrad/Kokoro-82M",
        revision="f3ff3571791e39611d31c381e3a41a3af07b4987",
        settings={"voice": "af_heart", "speed": 1.0},
        extension="mp3",
        estimated_startup_s=205,
        estimated_gen_s=1,
    ),
    "video": ModelSpec(
        model="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        revision="b8fff7315c768468a5333511427288870b2e9635",
        settings={
            # The only landscape size this model officially supports. Smaller sizes distort.
            "width": 1280,
            "height": 704,
            "num_frames": 121,
            "fps": 24,
            "num_inference_steps": 50,
            "guidance_scale": 5.0,
            "negative_prompt": WAN_NEGATIVE,
        },
        extension="mp4",
        estimated_startup_s=655,
        estimated_gen_s=470,
    ),
}


class Machine(BaseModel):
    """A one-GPU machine type and its USD per hour, as (GPU, each vCPU, each GB of RAM)."""

    model_config = ConfigDict(frozen=True)

    platform: str
    presets: tuple[str, ...]  # smallest first, which is the default
    rates: dict[Pricing, tuple[float, float, float]]


# All in eu-north1, next to the bucket. Each type can run out of free machines separately.
# Read 1 January 2027 from https://docs.nebius.com/compute/resources/pricing and
# https://docs.nebius.com/compute/virtual-machines/types
MACHINES: dict[Gpu, Machine] = {
    "l40s": Machine(
        platform="gpu-l40s-a",
        presets=(
            "1gpu-8vcpu-32gb",
            "1gpu-16vcpu-64gb",
            "1gpu-24vcpu-96gb",
            "1gpu-32vcpu-128gb",
            "1gpu-40vcpu-160gb",
        ),
        rates={"on-demand": (1.35, 0.012, 0.0032), "spot": (0.65, 0.006, 0.0016)},
    ),
    "l40s-amd": Machine(
        platform="gpu-l40s-d",
        presets=("1gpu-16vcpu-96gb", "1gpu-32vcpu-192gb", "1gpu-48vcpu-288gb"),
        rates={"on-demand": (1.35, 0.01, 0.0032), "spot": (0.65, 0.005, 0.0016)},
    ),
    # On-demand only: its spot price moves during the day, so the budget couldn't be checked.
    "h100": Machine(
        platform="gpu-h100-sxm", presets=("1gpu-16vcpu-200gb",), rates={"on-demand": (4.50, 0, 0)}
    ),
}


def usd_per_hour(gpu: Gpu, preset: str, pricing: Pricing) -> float:
    machine = MACHINES[gpu]
    if preset not in machine.presets:
        raise ValueError(f"{gpu} has no preset {preset}. Choose from: {', '.join(machine.presets)}")
    if pricing not in machine.rates:
        raise ValueError(f"{gpu} needs --pricing on-demand here: its spot price changes during the day.")
    _, cpu, ram = (int(number) for number in re.findall(r"\d+", preset))
    rates = machine.rates[pricing]
    return rates[0] + cpu * rates[1] + ram * rates[2]


class RunConfig(BaseModel):
    """Settings for a run. Those in CHANGEABLE can change on resume; the rest need a new run ID."""

    model_config = ConfigDict(frozen=True)

    backend: str = "fake"
    video_count: int = Field(default=10, ge=0)
    video_seed: int = 42
    max_retries: int = Field(default=2, ge=0)
    # Every Job pays for startup, so small retry rounds stay in one Job. A full run of 100 scenes
    # and 10 videos is 2 image, 1 speech and 2 video Jobs.
    items_per_job: dict[Role, int] = {"image": 50, "speech": 100, "video": 5}
    gpu_budget_usd: float = Field(default=5.0, gt=0)
    pricing: Pricing = "spot"
    # None means no LLM: prompts come from a template, and only the files are checked.
    llm_model: str | None = None
    judge_model: str | None = None
    gpu: Gpu = "l40s"
    video_preset: str | None = None  # a bigger machine, if the smallest runs out of RAM

    @property
    def platform(self) -> str:
        return MACHINES[self.gpu].platform

    def preset(self, role: Role) -> str:
        return (role == "video" and self.video_preset) or MACHINES[self.gpu].presets[0]

    def rate(self, role: Role) -> float:
        return usd_per_hour(self.gpu, self.preset(role), self.pricing)

    def split(self, role: Role, items: list[str]) -> list[list[str]]:
        """Divide work evenly between as few Jobs as the limit allows."""
        jobs = math.ceil(len(items) / self.items_per_job[role])
        return [items[i::jobs] for i in range(jobs)]

    def stage_estimate_usd(self, role: Role, items: int) -> float:
        """One round of this stage, before any retries."""
        return sum(self.job_estimate_usd(role, len(job)) for job in self.split(role, [""] * items))

    def job_estimate_usd(self, role: Role, items: int) -> float:
        spec = MODELS[role]
        seconds = spec.estimated_startup_s + items * spec.estimated_gen_s
        return seconds * self.rate(role) / 3600


# These decide where the work runs and what it costs, not what is asked for.
CHANGEABLE = {"gpu_budget_usd", "pricing", "gpu", "video_preset"}
