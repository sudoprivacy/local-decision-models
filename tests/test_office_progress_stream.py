"""Real MossWork middleware and streaming protocol with a gated, synthetic device turn."""
import asyncio
import importlib.util
import sys
import threading
from pathlib import Path
from unittest.mock import patch

import pytest


def test_office_progress_reaches_graph_stream_before_device_reply():
    pytest.importorskip("moss_harness")
    from langchain.agents import create_agent
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from langchain_core.messages import HumanMessage
    from moss_harness.protocols.langgraph import LangGraphProtocol

    root = Path(__file__).resolve().parents[1] / "plugins/office-lamp"
    spec = importlib.util.spec_from_file_location("office_progress_test", root / "main.py",
                                                  submodule_search_locations=[str(root)])
    plugin = importlib.util.module_from_spec(spec)
    observed, accepted = threading.Event(), threading.Event()

    def gated_route(request, context):
        plugin.device_progress(request, "state_read")
        assert observed.wait(5)
        plugin.device_progress(request, "power_ack")
        assert accepted.wait(5)
        return plugin.chat_reply("已读回关闭")

    async def collect():
        graph = create_agent(FakeListChatModel(responses=["unused"]), middleware=[plugin.LampTurn()])
        protocol = LangGraphProtocol(graph=graph)
        stages = []
        async for event in protocol.stream([HumanMessage(content="关灯")], {}):
            if event["type"] == "custom":
                data = event["data"]
                assert set(data) == {"kind", "stage"} and data["kind"] == "device_progress"
                stages.append(data["stage"])
                (observed if data["stage"] == "state_read" else accepted).set()
            if event["type"] == "token":
                assert accepted.is_set()
                stages.append(event["content"])
        assert stages == ["state_read", "power_ack", "已读回关闭"]

    with patch.dict(sys.modules, {spec.name: plugin}):
        spec.loader.exec_module(plugin)
        with patch.object(plugin, "route", gated_route):
            asyncio.run(collect())
