"""Language model access: one OpenAI-compatible API, Nebius Token Factory by default."""

import asyncio
import os
import threading
from collections.abc import Coroutine, Sequence
from functools import cache
from pathlib import Path
from typing import Any

import requests
from pydantic import BaseModel

# No start-up banner, and no daily version check over the network.
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")

from pydantic_ai import Agent, PromptedOutput, RunUsage, UnexpectedModelBehavior, UsageLimits  # noqa: E402
from pydantic_ai.models import Model  # noqa: E402

DEFAULT_URL = "https://api.tokenfactory.nebius.com/v1/"
# Plans scenes, runs the agent and judges pictures. It reads images and is not one of the media
# models it judges. The course's judge, Gemma 3 27B, left Token Factory on 21 December 2026.
DEFAULT_MODEL = "zai-org/GLM-5.3-Flash"
PROMPTS = Path(__file__).parent / "prompts"


def prompt(name: str) -> str:
    return (PROMPTS / f"{name}.md").read_text(encoding="utf-8")


class BadAnswer(RuntimeError):
    """The model kept answering in the wrong shape. usd is what those answers cost."""

    def __init__(self, message: str, usd: float) -> None:
        super().__init__(message)
        self.usd = usd


@cache
def _loop() -> asyncio.AbstractEventLoop:
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True, name="llm").start()
    return loop


def start(work: Coroutine) -> Any:
    """Run on one shared background loop, so calls work from any thread and share connections."""
    return asyncio.run_coroutine_threadsafe(work, _loop())


class LLM:
    """One model and its price in USD per token."""

    def __init__(self, name: str, model: Model, usd_in: float, usd_out: float) -> None:
        self.name = name
        self.model = model
        self.usd_in = usd_in
        self.usd_out = usd_out

    def cost(self, usage: RunUsage) -> float:
        return usage.input_tokens * self.usd_in + usage.output_tokens * self.usd_out

    def ask[T: BaseModel](
        self, instructions: str, content: Sequence[Any], answer: type[T]
    ) -> tuple[T, float]:
        """Ask once, with up to two corrections if the answer doesn't fit. Returns it and its cost."""
        agent = Agent(
            self.model,
            output_type=PromptedOutput(answer),
            instructions=instructions,
            retries=2,
            model_settings={"temperature": 0},
        )
        usage = RunUsage()
        try:
            limits = UsageLimits(request_limit=5)
            result = start(agent.run(list(content), usage=usage, usage_limits=limits)).result()
        except UnexpectedModelBehavior as error:
            raise BadAnswer(f"{self.name} gave no usable answer: {error}", self.cost(usage)) from error
        return result.output, self.cost(usage)


def connect(name: str, needs_images: bool = False) -> LLM:
    """Look the model up first: a retired model or a missing price should stop a run before it starts."""
    url = os.getenv("LLM_BASE_URL", "").strip() or DEFAULT_URL
    key = os.getenv("NEBIUS_API_KEY", "").strip()
    if not key:
        raise ValueError("Set NEBIUS_API_KEY in .env, or use --no-llm.")
    found = _catalog(url, key).get(name)
    if found is None:
        raise ValueError(f"The model {name} is not available at {url}. Choose another with --llm-model.")
    modality = (found.get("architecture") or {}).get("modality") or ""
    if needs_images and modality and "image" not in modality.split("->")[0]:
        raise ValueError(
            f"The model {name} can't read images ({modality}). Choose another with --judge-model."
        )
    try:
        usd_in, usd_out = (float(found["pricing"][part]) for part in ("prompt", "completion"))
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"The API lists no price for {name}, so its cost can't be tracked.") from None

    from openai import AsyncOpenAI
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    # A busy model answers "overloaded" now and then. The client waits and tries again.
    client = AsyncOpenAI(base_url=url, api_key=key, max_retries=6, timeout=180)
    return LLM(name, OpenAIChatModel(name, provider=OpenAIProvider(openai_client=client)), usd_in, usd_out)


@cache
def _catalog(url: str, key: str) -> dict[str, dict[str, Any]]:
    answer = requests.get(
        f"{url.rstrip('/')}/models",
        params={"verbose": "true"},
        headers={"Authorization": f"Bearer {key}"},
        timeout=30,
    )
    if answer.status_code in (401, 403):
        raise ValueError("The model API refused NEBIUS_API_KEY. Check the key in .env.")
    answer.raise_for_status()
    return {model["id"]: model for model in answer.json()["data"]}
