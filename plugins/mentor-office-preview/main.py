"""Preview only inside one registered employee conversation in office MossWork."""

import asyncio
import json
import os
from pathlib import Path

from langchain.agents.middleware import ModelResponse
from langchain_core.messages import AIMessage, HumanMessage
from moss_harness.middleware.runtime import runtime_config
from moss_harness.plugins import AgentMiddleware

from .protocol import preview, unique


def binding():
    path = Path(os.environ["MOSSWORK_HOME"]) / "mentor-office-preview.private.json"
    data = json.loads(path.read_bytes(), object_pairs_hook=unique)
    if (
        set(data) != {"mode", "actor", "thread", "agent", "mentor"}
        or not all(type(v) is str and v for v in data.values())
        or data["mode"] != "synthetic-only"
    ):
        raise ValueError("invalid registration")
    return data


def reply(text):
    return ModelResponse(result=[AIMessage(content=text)])


class OfficePreview(AgentMiddleware):
    def __init__(self, context):
        self.context = context

    async def awrap_model_call(self, request, handler):
        try:
            cfg = runtime_config(request).get("configurable") or {}
            policy = binding()
        except Exception:
            return reply("试用登记暂不可用。未提交指令。")
        # Hook plugins can be enabled by default on newly created unrelated experts.
        if cfg.get("thread_id") != policy["thread"] and cfg.get("agent_id") != policy["agent"]:
            return await handler(request)
        if (
            str(cfg.get("user")) != policy["actor"]
            or cfg.get("thread_id") != policy["thread"]
            or cfg.get("agent_id", policy["agent"]) != policy["agent"]
        ):
            return reply("请回到原来的「住宅方案试用」对话。未提交指令。")
        try:
            messages = request.state.get("messages") or []
            last = messages[-1] if messages else None
            if (
                not isinstance(last, HumanMessage)
                or not last.id
                or cfg.get("mosswork_cron_occurrence") is not None
                or last.additional_kwargs.get("mosswork_cron_occurrence") is not None
                or type(last.content) is not str
                or not last.content.strip()
                or len(last.content) > 300
            ):
                return reply("本对话只预览一条简短文字指令。未操作设备，未创建预约。")
            text = await asyncio.to_thread(
                preview, request.model, self.context, policy["mentor"], last.content
            )
            if binding() == policy:
                return reply(text)
        except Exception:
            pass
        return reply("本次没有取得有效的试用方案。未操作设备，未创建预约。")


def setup(ctx):
    ctx.middleware(OfficePreview(ctx), priority=100)
