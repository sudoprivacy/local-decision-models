"""Exercise the office preload through MossWork's Dashboard message processor.

Run with the paired MossWork interpreter. Each arm starts in a clean child
process. The agent, granted model, user and stores are synthetic. No chat is
submitted to a server. The timer starts at a prepared Dashboard message and
ends when GlobalProcessor hands it to the test agent, before model inference.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def _child(preload):
    import asyncio
    import gc
    import time
    from types import SimpleNamespace as NS
    from unittest.mock import AsyncMock, MagicMock

    def offline(event, args):
        if event in {"socket.connect", "socket.bind", "socket.sendto", "subprocess.Popen", "os.system"}:
            raise AssertionError(event)

    loop = asyncio.new_event_loop()
    sys.addaudithook(offline)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from octop.api.app import build_app  # noqa: F401

    # The device protocol is already loaded when the web routes are registered.
    from octop.api.routers import chat, company_runtime, devices  # noqa: F401
    from octop.api.routers.chat.models import ChatTurnBody
    from octop.api.routers.chat.turn import (
        PreparedDashboardTurn,
        build_dashboard_inbound,
        content_parts_from_dashboard_turn,
    )
    from octop.infra import server  # noqa: F401
    from octop.infra.gateway.hitl.coordinator import HitlChannelCoordinator
    from octop.infra.gateway.process.processor import GlobalProcessor
    from octop.infra.gateway.slash.dispatcher import SlashDispatcher
    from office_chat_preload import _preload_office_chat

    MODULES = (
        "octop.infra.metrics",
        "octop.infra.history.recorder",
        "octop.infra.history.trajectory.turn_context",
        "octop.infra.agents.conversation_mode",
    )

    class OfficeTurn:
        def __init__(self, service):
            self.service = service
            self.trace = {}
            self.origin = 0
            row = NS(
                user_id=1,
                config_json="{}",
                default_model="office/test",
                kind="personal",
                agent_id="synthetic",
                disabled=False,
                name="synthetic",
                type="personal",
            )
            agents = NS(get=lambda *a: row)
            user = NS(
                user_id=1,
                username="synthetic-user",
                role="employee",
                disabled=False,
                locale="zh-CN",
                language="zh-CN",
            )
            users = NS(get=lambda *a: user)
            self.agent = MagicMock()
            self.agent.paths.root = Path.cwd()
            self.agent.get_agent.return_value = NS(workspace=None)
            self.agent.get_config.return_value = {}
            self.agent._repos.user_repo = users
            self.agent.stream = self.stream
            self.agent.merge_turn_mcp_servers.return_value = None
            self.agent.prepare_chat_mcp = AsyncMock(return_value=[])
            self.agent.overlap_dashboard_context.return_value = True
            thread = NS(conversation_mode="craft", pending_plan_path=None)
            threads = MagicMock()
            threads.get_thread.return_value = thread
            traj = MagicMock()
            traj.has_kind.return_value = False
            traj.observe_chunk.side_effect = self.event
            self.processor = GlobalProcessor(
                agent_manager=self.agent,
                thread_registry=threads,
                audit_repo=MagicMock(),
                agent_repo=agents,
                user_repo=users,
                connector_repo=MagicMock(),
                dispatcher=SlashDispatcher(),
                usage_repo=None,
                gateway=None,
                hitl=HitlChannelCoordinator(),
                trajectory_service=traj,
            )
            self.processor._resolve_harness_model = lambda *a, **k: "office/test"
            self.processor._resolve_reasoning_overrides = lambda *a, **k: None
            self.processor._trajectory_workspace_files = AsyncMock(return_value=[])
            self.processor._trajectory_enabled_skill_names = AsyncMock(return_value=[])
            self.processor._trajectory_system_prompt = lambda *a: "test"
            self.processor._record_turn_history = AsyncMock(return_value=None)

        def elapsed(self):
            return round(1000 * (time.perf_counter() - self.origin), 3)

        def event(self, agent_id, thread_id, chunk):
            if chunk.get("type") == "user":
                self.trace["user"] = self.elapsed()

        async def stream(self, agent_id, request, **kwargs):
            self.trace["stream"] = self.elapsed()
            try:
                assert agent_id == "synthetic"
                assert len(request["messages"]) == 1
                txt = request["messages"][0]["content"]
                if isinstance(txt, list):
                    txt = txt[0]["text"]
                assert txt == self.text
                await self.service(self, txt, kwargs["_dashboard_context"])
            except BaseException as exc:
                self.error = exc
                raise
            yield {"type": "token", "content": "ok"}

        async def send(self, text):
            self.error = None
            self.text = text
            self.trace = {}
            self.origin = time.perf_counter()
            turn = ChatTurnBody(
                messages=[{"role": "user", "content": text}],
                mcp_servers=[],
                skills=[],
                thread_id="synthetic-thread",
            )
            prepared = PreparedDashboardTurn(
                thread_id=turn.thread_id,
                session_key="isolated",
                mcp_servers=[],
                skills=[],
                model_ref=None,
                inbound_content=content_parts_from_dashboard_turn(turn),
                composer_context=None,
                inbound_attachments=[],
            )
            msg = build_dashboard_inbound(
                agent_id="synthetic", user_id=1, prepared=prepared, turn=turn, ws_connection_id="isolated"
            )
            self.trace["inbound"] = self.elapsed()
            frames = [c async for c in self.processor.iter_turn_chunks(msg)]
            if self.error is not None:
                raise self.error
            assert [c["type"] for c in frames] == ["token", "done"]
            assert 0 <= self.trace["user"] <= self.trace["stream"]
            return self.trace

    async def synthetic(turn, txt, observe):
        await observe()

    try:
        assert "octop.infra.devices.tasks" in sys.modules
        before = [n in sys.modules for n in MODULES]
        if preload:
            assert _preload_office_chat() is not None
        gc.collect(2)
        gc.freeze()
        probe = OfficeTurn(synthetic)
        ready = [n in sys.modules for n in MODULES]
        start = set(sys.modules)
        records = [loop.run_until_complete(probe.send("打开测试灯")) for _ in range(3)]
        late = sorted(n for n in set(sys.modules) - start if n in MODULES)
        print(json.dumps(dict(before=before, ready=ready, late=late, records=records)))
    finally:
        loop.close()


if __name__ == "__main__":
    _child(sys.argv[1] == "preload")


def test_dashboard_preload_moves_first_use_before_the_turn(tmp_path):
    pytest.importorskip("octop")
    results = []
    for option in ("baseline", "preload"):
        completed = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()), option],
            cwd=tmp_path,
            capture_output=True,
            check=False,
            timeout=90,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            env=dict(os.environ, PYTHONPATH=os.pathsep.join(str(Path(p).resolve()) for p in sys.path if p)),
        )
        assert completed.returncode == 0, completed.stderr.decode("utf8", "replace")[-1500:]
        result = json.loads(completed.stdout.splitlines()[-1])
        for r in result["records"]:
            assert 0 <= r["inbound"] <= r["user"] <= r["stream"]
        results.append(result)
    before, after = results
    assert before["before"] == after["before"]
    assert before["late"], "The cold run no longer exercises a lazy import"
    assert all(after["ready"])
    assert not after["late"]
