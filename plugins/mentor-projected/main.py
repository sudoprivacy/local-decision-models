"""Opt-in synthetic mentor comparison. Never installed on an office agent."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .base import PreviewOnly
from .mentor.comparison import compare_turn, render_comparison
from .mentor.nine_wire import LAMPS
from .mentor.privacy import Context, _unique_object
from .mentor.protected import ProtectedLab
from .mentor.web import guarded_preview


def binding():
    path = Path(os.environ["MOSSWORK_HOME"]) / "mentor-projected.private.json"
    data = json.loads(path.read_bytes(), object_pairs_hook=_unique_object)
    if (
        data.get("mode") != "projected-synthetic-v1"
        or data.get("consent") is not True
        or not all(type(data.get(k)) is str and data[k] for k in ("actor", "agent", "thread"))
    ):
        raise ValueError("missing_binding")
    return data


class Projected(PreviewOnly):
    binding = staticmethod(binding)

    def __init__(self):
        super().__init__()
        self.gate = None
        self.used = set()

    def _close(self):
        self.gate = None
        self.pending = None
        super()._close()

    def _prepare(self):
        # Prepare only an empty local mount and its negative control. No input,
        # session identifiers or provider requests enter this thread.
        manifest = Path(os.environ["LOCALAPPDATA"]) / "LocalDecisionModels" / "mentor-projected-lab.json"
        self.gate = ProtectedLab(manifest)
        self.stack.callback(self.gate.close)
        pool = self.stack.enter_context(ThreadPoolExecutor(max_workers=1))
        self.pending = pool.submit(self.gate.__enter__)

    def _plan(self, raw, expected, turn, handshake_ms):
        if turn in self.used or len(self.used) >= 256:
            return "对照未提交。本会话不重复处理同一消息，每次加载最多处理 256 条。未操作设备，未创建预约。"
        self.used.add(turn)

        def context():
            current = self.binding()
            if current != expected:
                raise ValueError("binding_changed")
            return Context(current["actor"], current["thread"], "synthetic-v1", LAMPS, True, False)

        out = compare_turn(
            raw,
            probe=self.session,
            context=context,
            adapter=self.gate,
            start_gate=self.pending.result,
            plan_local=guarded_preview,
        )
        if out["state"] == "failed" or out["reason"] in ("local_failed", "local_review_failed"):
            self._close()
        return render_comparison(out, handshake_ms=handshake_ms)


def setup(ctx):
    ctx.middleware(Projected(), priority=100)
