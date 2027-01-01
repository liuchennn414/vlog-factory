"""An agent that runs the factory through four tools.

The model decides what to do next. The code decides what is allowed: stage order, a person's
approval, the budget and the retry limit are all enforced here or in the pipeline, not in the prompt.
"""

import asyncio
import threading
import time
from collections.abc import Callable
from queue import Empty, Queue
from typing import Any

from pydantic_ai import Agent, RunUsage, UsageLimits
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel

from vlog_factory.config import ROLES, Role
from vlog_factory.llm import prompt, start
from vlog_factory.pipeline import Pipeline, RunPaused

MAX_WAIT_MINUTES = 10
# A full run is about 20 calls. This stops an agent that goes round in circles.
MAX_LLM_CALLS = 80


class Operator:
    """The four tools. They share one pipeline and never run at the same time."""

    def __init__(self, pipeline: Pipeline, approve: Callable[[Role, float], bool]) -> None:
        self.pipeline = pipeline
        self.approve = approve
        self.paused = ""
        self.stopped = threading.Event()
        self.one_at_a_time = threading.Lock()

    def get_run_summary(self) -> dict[str, Any]:
        """What is done, what is left, what was rejected and why, and what it has cost so far."""
        pipeline, manifest = self.pipeline, self.pipeline.manifest
        retries = manifest.config.max_retries
        rejections = [
            f"{scene_id} {role} attempt {attempt.number}: {'; '.join(attempt.reasons)}"
            for scene_id, record in manifest.records.items()
            for role, attempts in record.assets.items()
            for attempt in attempts
            if attempt.state == "rejected"
        ]
        summary = {
            "run_id": manifest.run_id,
            "scenes": len(manifest.records),
            "videos_wanted": min(manifest.config.video_count, len(manifest.records)),
            "assets": {
                role: {
                    "accepted": sum(r.accepted(role) is not None for r in manifest.records.values()),
                    "given_up": sum(r.rejected(role, retries) for r in manifest.records.values()),
                    "attempts": sum(len(r.assets.get(role, [])) for r in manifest.records.values()),
                }
                for role in ROLES
            },
            "unfinished_stages": pipeline.unfinished(),
            "open_jobs": [{"job_id": job.job_id, "stage": job.role} for job in pipeline.open_jobs()],
            "recent_rejections": rejections[-10:],
            "gpu_usd": round(manifest.gpu_usd, 3),
            "gpu_budget_usd": manifest.config.gpu_budget_usd,
            "llm_usd": round(manifest.llm_usd, 4),
        }
        return summary | ({"paused": self.paused} if self.paused else {})

    def submit_media_jobs(self, stage: Role) -> dict[str, Any]:
        """Start the paid GPU Jobs for one stage. Returns their job IDs at once, without waiting."""
        unfinished, manifest = self.pipeline.unfinished(), self.pipeline.manifest
        if stage not in unfinished:
            return self._refuse(f"The {stage} stage is already finished.")
        if stage != unfinished[0]:
            return self._refuse(f"Finish the {unfinished[0]} stage first.")
        if stage not in manifest.approved:
            count = len(self.pipeline.targets(stage)) if stage == "video" else len(manifest.records)
            if not self.approve(stage, manifest.config.stage_estimate_usd(stage, count)):
                self.paused = f"A person did not approve the {stage} stage."
                return {"not_approved": stage} | self.get_run_summary()
            manifest.approved.append(stage)  # saved with the next step
        return self._step(stage)

    def check_jobs(self, wait_minutes: int = 5) -> dict[str, Any]:
        """Ask how the open Jobs are doing. Waits up to wait_minutes (at most 10) for one to end."""
        give_up = time.monotonic() + 60 * max(0, min(wait_minutes, MAX_WAIT_MINUTES))
        while True:
            jobs = []
            for job in self.pipeline.open_jobs():
                status = self.pipeline.backend.status(job.job_id)
                jobs.append(
                    {"job_id": job.job_id, "stage": job.role, "state": status.state, "detail": status.detail}
                )
            ended = [job["job_id"] for job in jobs if job["state"] != "running"]
            if ended or not jobs or time.monotonic() >= give_up:
                return {"jobs": jobs, "ended": ended} | self.get_run_summary()
            if self.stopped.wait(self.pipeline.poll_s):
                raise RuntimeError("Stopped.")

    def resume_run(self) -> dict[str, Any]:
        """Collect what ended Jobs made, judge it, and start any retries. Doesn't wait."""
        approved = self.pipeline.manifest.approved
        if not approved:
            return self._refuse("No stage has been started yet. Use submit_media_jobs.")
        return self._step(max(approved, key=ROLES.index))

    def _step(self, stage: Role) -> dict[str, Any]:
        # After a pause, only a person may continue: a broken Job would fail, and bill, again.
        if not self.paused:
            try:
                self.pipeline.step(stage)
            except RunPaused as reason:
                self.paused = str(reason)
        return self.get_run_summary()

    def _refuse(self, reason: str) -> dict[str, Any]:
        return {"refused": reason} | self.get_run_summary()

    def tools(self) -> list[Callable[..., Any]]:
        """The tools as the agent sees them. Each runs in its own thread, because they block."""

        async def call(name: str, **arguments: Any) -> dict[str, Any]:
            self.pipeline.events.add("agent_tool", tool=name, **arguments)
            loop = asyncio.get_running_loop()
            answer: asyncio.Future = loop.create_future()

            def settle(result: Any, error: Exception | None) -> None:
                if not answer.done():
                    answer.set_exception(error) if error else answer.set_result(result)

            def work() -> None:
                result, error = None, None
                try:
                    with self.one_at_a_time:
                        result = getattr(self, name)(**arguments)
                except Exception as caught:
                    error = caught
                loop.call_soon_threadsafe(settle, result, error)

            # A daemon thread, so Ctrl-C can end the program while a tool waits for a Job.
            threading.Thread(target=work, daemon=True, name=name).start()
            return await answer

        async def get_run_summary() -> dict[str, Any]:
            return await call("get_run_summary")

        async def submit_media_jobs(stage: Role) -> dict[str, Any]:
            return await call("submit_media_jobs", stage=stage)

        async def check_jobs(wait_minutes: int = 5) -> dict[str, Any]:
            return await call("check_jobs", wait_minutes=wait_minutes)

        async def resume_run() -> dict[str, Any]:
            return await call("resume_run")

        wrapped = [get_run_summary, submit_media_jobs, check_jobs, resume_run]
        for tool in wrapped:
            tool.__doc__ = getattr(self, tool.__name__).__doc__
        return wrapped


def run_agent(
    pipeline: Pipeline,
    model: Model,
    approve: Callable[[Role, float], bool],
    cost: Callable[[RunUsage], float] = lambda usage: 0.0,
) -> str:
    """Let the agent work until it stops, and return its report.

    approve is called here, on the main thread, so a question in the terminal works as usual.
    """
    questions: Queue[tuple[Role, float]] = Queue()
    answers: Queue[bool] = Queue()

    def ask(stage: Role, usd: float) -> bool:
        questions.put((stage, usd))
        return answers.get()

    operator = Operator(pipeline, ask)
    agent = Agent(model, name="operator", instructions=prompt("agent-v1"), tools=operator.tools(), retries=2)
    usage = RunUsage()
    limits = UsageLimits(request_limit=MAX_LLM_CALLS)
    work = start(agent.run("Produce this run from start to finish.", usage=usage, usage_limits=limits))
    try:
        while not work.done():
            try:
                question = questions.get(timeout=0.2)
            except Empty:
                continue
            answers.put(approve(*question))
        return work.result().output
    finally:
        operator.stopped.set()
        work.cancel()
        spent = cost(usage)
        pipeline.events.add("agent_stopped", llm_calls=usage.requests, usd=round(spent, 5))
        # After Ctrl-C a tool may still be saving. Wait for it, so two threads never save at once.
        if spent and operator.one_at_a_time.acquire(timeout=10):
            pipeline.add_agent_cost(spent)
            operator.one_at_a_time.release()


def scripted_model() -> Model:
    """Follows the agent's instructions without an LLM, for the free demo and the tests."""

    def act(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
        if not returns:
            return ModelResponse(parts=[ToolCallPart("get_run_summary", {})])
        last, seen = returns[-1].tool_name, returns[-1].content
        if "paused" in seen:
            return ModelResponse(parts=[TextPart(f"Stopped: {seen['paused']}")])
        if seen["open_jobs"]:
            ready = last == "check_jobs" and seen["ended"]
            return ModelResponse(parts=[ToolCallPart("resume_run" if ready else "check_jobs", {})])
        if seen["unfinished_stages"]:
            stage = seen["unfinished_stages"][0]
            return ModelResponse(parts=[ToolCallPart("submit_media_jobs", {"stage": stage})])
        made = ", ".join(f"{count['accepted']} {role}" for role, count in seen["assets"].items())
        return ModelResponse(parts=[TextPart(f"Finished. Accepted: {made}.")])

    return FunctionModel(act)
