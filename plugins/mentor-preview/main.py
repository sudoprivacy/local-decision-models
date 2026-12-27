"""Bound MossWork 0.0.11 lab. No gateway, scheduler, model fallback or device handles."""

import asyncio
import json
import os
import threading
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

from langchain.agents.middleware import ModelResponse
from langchain_core.messages import AIMessage, HumanMessage
from moss_harness.middleware.runtime import runtime_config
from moss_harness.plugins import AgentMiddleware

from .mentor.session import PreviewSession, connect
from .mentor.web import guarded_preview, render


def binding():
    path = Path(os.environ["MOSSWORK_HOME"]) / "mentor-preview.private.json"
    data = json.loads(path.read_bytes())
    if data.get("mode") != "preview-only" or not all(
        type(data.get(k)) is str and data[k] for k in ("actor", "thread", "agent")
    ):
        raise ValueError("missing_binding")
    return data


def reply(text):
    return ModelResponse(result=[AIMessage(content=text)])


class PreviewOnly(AgentMiddleware):
    """Enable only on the dedicated lab agent and refuse all other turns there."""

    binding = staticmethod(binding)

    def __init__(self):
        self.lock = threading.Lock()
        self.stack = ExitStack()
        self.session = None
        self.timer = None

    def _close(self):
        self.session = None
        self.stack.close()

    def _idle(self):
        with self.lock:
            if self.timer is threading.current_thread():
                self._close()
                self.timer = None

    def _plan(self, raw, expected, turn, handshake_ms):
        result = guarded_preview(raw, probe=self.session)
        if result["结果"] in ("local_failed", "local_review_failed"):
            self._close()
        return render(result, handshake_ms=handshake_ms)

    def _prepare(self):
        """Optional local initialization, before the first DGX handshake."""

    def _invoke(self, raw, expected, turn):
        with self.lock:
            if self.binding() != expected:
                raise ValueError("binding_changed")
            if self.timer:
                self.timer.cancel()
            try:
                handshake_ms = 0
                if self.session is None or not self.session.connected():
                    self._close()
                    start = perf_counter()
                    self._prepare()
                    try:
                        self.session = connect(self.stack, PreviewSession)
                    except OSError:
                        self._close()
                        return "合成房间 · 仅预览\n\n未连上 DGX。指令未提交，未操作设备，未创建预约。"
                    handshake_ms = round(1000 * (perf_counter() - start))
                self.session.samples.clear()
                result = self._plan(raw, expected, turn, handshake_ms)
                if self.binding() != expected:
                    raise ValueError("binding_changed")
                return result
            except Exception:
                self._close()
                raise
            finally:
                self.timer = threading.Timer(120, self._idle)
                self.timer.daemon = True
                self.timer.start()

    async def awrap_model_call(self, request, handler):
        try:
            cfg = runtime_config(request).get("configurable") or {}
            policy = self.binding()
            if not (
                str(cfg.get("user")) == policy["actor"]
                and cfg.get("thread_id") == policy["thread"]
                and cfg.get("agent_id", policy["agent"]) == policy["agent"]
            ):
                return reply("请进入已登记的方案试用对话。本次没有调用模型或设备。")
            messages = request.state.get("messages", [])
            last = messages[-1] if messages else None
            if (
                not isinstance(last, HumanMessage)
                or not last.id
                or type(last.content) is not str
                or not last.content.strip()
                or len(last.content) > 300
                or cfg.get("mosswork_cron_occurrence")
                or last.additional_kwargs.get("mosswork_cron_occurrence")
            ):
                return reply("本对话只预览一条简短文字指令。未操作设备。")
            return reply(await asyncio.to_thread(self._invoke, last.content, policy, last.id))
        except Exception:
            return reply("本次没有取得有效的方案回执。未操作设备，未创建预约。")


def setup(ctx):
    ctx.middleware(PreviewOnly(), priority=100)
