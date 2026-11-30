"""Opt-in middleware for one authenticated dashboard conversation."""

import asyncio
import http.client
import json
import os
from pathlib import Path

from langchain.agents.middleware import ModelResponse
from langchain_core.messages import AIMessage, HumanMessage
from moss_harness.middleware.runtime import runtime_config
from moss_harness.plugins import AgentMiddleware


def route(request):
    policy_path = Path(
        os.environ.get("MOSSWORK_LAMP_BINDING", str(Path.home() / ".mosswork/office-lamp-binding.json"))
    )
    if not policy_path.is_file():
        return None
    policy = json.loads(policy_path.read_bytes())
    cfg = runtime_config(request).get("configurable") or {}
    if str(cfg.get("thread_id")) != policy["thread"] or str(cfg.get("user")) != policy["actor"]:
        return None
    # Other middleware can add workspace context to the model-facing copy.
    # Use the latest original graph turn for the bound authenticated thread.
    messages = request.state.get("messages", [])
    last = messages[-1] if messages else None
    if not isinstance(last, HumanMessage) or not last.id:
        return ModelResponse(result=[AIMessage(content="本次没有可核验的单灯请求。")])
    text = last.content
    if (
        isinstance(text, list)
        and len(text) == 1
        and isinstance(text[0], dict)
        and text[0].get("type") == "text"
    ):
        text = text[0].get("text")
    if not isinstance(text, str) or text.strip() not in {"打开办公室演示灯", "打开办公室的演示灯"}:
        return ModelResponse(result=[AIMessage(content="这个会话只接受「打开办公室演示灯」。")])
    # Windows Docker Desktop reaches the host loopback through its internal DNS name.
    host = policy["host"]
    if host not in ("127.0.0.1", "localhost", "host.docker.internal"):
        raise ValueError("site bridge must be local to this web host")
    conn = http.client.HTTPConnection(host, policy["port"], timeout=200)
    body = {
        "actor": policy["actor"],
        "thread": policy["thread"],
        "message": last.id,
        "text": text.strip(),
    }
    reply = "尚未取得现场回执。请核对现场账本后再安排下一次试验。"
    try:
        conn.request(
            "POST",
            "/lamp-turn",
            json.dumps(body).encode(),
            {"Authorization": "Bearer " + policy["service_key"], "Content-Type": "application/json"},
        )
        response = conn.getresponse()
        raw = response.read(4097)
        if response.status == 403:
            reply = "本次会话或操作没有可用的现场授权。"
        elif response.status == 200 and len(raw) <= 4096:
            receipt = json.loads(raw)
            label = "模拟设备" if receipt.get("environment") == "fixture" else "办公室演示灯"
            summary = {
                "applied": "网关已读回开启",
                "already_on": "网关报告已开启，本次无需发令",
                "action_held": "模型建议与本次操作不一致，已停止",
                "scoring_failed": "模型未返回有效建议",
                "observation_failed": "未取得目标灯的有效读数",
                "approval_expired": "本次授权已到期",
                "pending_reconciliation": "执行结果待现场核对",
            }
            reply = (
                label + " · " + summary[receipt["status"]] + "\n\n" + json.dumps(receipt, ensure_ascii=False)
            )
    except (OSError, http.client.HTTPException, ValueError, KeyError):
        pass
    finally:
        conn.close()
    return ModelResponse(result=[AIMessage(content=reply)])


class LampTurn(AgentMiddleware):
    def wrap_model_call(self, request, handler):
        result = route(request)
        return result if result is not None else handler(request)

    async def awrap_model_call(self, request, handler):
        result = await asyncio.to_thread(route, request)
        return result if result is not None else await handler(request)


def setup(ctx):
    ctx.middleware(LampTurn(), priority=100)
