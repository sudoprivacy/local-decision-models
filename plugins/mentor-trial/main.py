"""Opt-in acceptance only. No office credentials or dispatch code in MossWork."""

import asyncio
import os
from pathlib import Path

from langchain.agents.middleware import ModelResponse
from langchain_core.messages import AIMessage, HumanMessage
from moss_harness.middleware.runtime import runtime_config
from moss_harness.plugins import AgentMiddleware

from .bridge import forward


class Trial(AgentMiddleware):
    async def awrap_model_call(self, request, handler):
        try:
            cfg = runtime_config(request).get("configurable") or {}
            last = request.state["messages"][-1]
            if (
                not isinstance(last, HumanMessage)
                or not last.id
                or cfg.get("user") is None
                or not cfg.get("thread_id")
                or cfg.get("mosswork_cron_occurrence")
                or last.additional_kwargs.get("mosswork_cron_occurrence")
            ):
                raise ValueError("not_interactive")
            answer = await asyncio.to_thread(
                forward,
                Path(os.environ["MOSSWORK_HOME"]) / "mentor-trial.private.sqlite",
                str(cfg["user"]),
                cfg["thread_id"],
                cfg.get("agent_id"),
                last.id,
                last.content,
            )
        except Exception:
            answer = "无法核对这次试验的回执。请查看现场读数，不要重复发送。"
        return ModelResponse(result=[AIMessage(content=answer)])


def setup(ctx):
    ctx.middleware(Trial(), priority=100)
