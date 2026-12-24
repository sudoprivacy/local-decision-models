"""The UI can report a verified previous scene while the follow-up owns the graph."""

import asyncio
import hashlib
import json
import os
import sys
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as Obj
from unittest.mock import AsyncMock, Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packaging" / "office-windows"))
import office_history_ready as history  # noqa: E402

SCOPE = (1, "desk", "office", "session", "model")


def projection():
    ack = json.dumps({"type": "ai", "data": {"id": "ack", "additional_kwargs": {"office_power_ack_for": "request"}}})
    rows = [Obj(seq=5, message_id="request", role="human"),
            Obj(seq=6, message_id="ack", role="ai", message_json=ack)]
    repo = Obj(projection_status=lambda _: "ready", head=lambda _: rows[-1].seq,
               range_rows=lambda *args: rows[-3:])
    return repo, rows


def test_only_current_committed_scene_with_immediately_following_question():
    repo, rows = projection()
    def ready():
        return history._latest_scene_ack(repo, "office", "request", "next")
    assert ready()
    rows.append(Obj(seq=7, message_id="next", role="human"))
    assert ready()
    rows[-1].seq += 1
    assert not ready()
    rows[-1].seq -= 1
    rows[-1].message_id = "unrelated"
    assert not ready()
    rows.pop()
    rows[0].message_id = "previous"
    assert not ready()
    rows[0].message_id = "request"
    rows[1].message_json = rows[1].message_json.replace("request", "previous")
    assert not ready()
    repo, rows = projection()
    repo.head = Mock(side_effect=[6, 7])
    assert not ready()
    repo.head = lambda _: 6
    repo.projection_status = lambda _: "pending"
    assert not ready()


@pytest.mark.parametrize("case", [
    "busy", "projected_input", "no_followup", "not_verified", "cancelled_worker", "not_scene",
    "bad_projection", "new_turn", "old_session", "changed_marker", "changed_binding", "denied",
    "revoked_during_check", "other_graph", "socket_error", "socket_busy", "released_before_delay",
])
def test_notice_requires_authorized_confirmed_scene_and_never_owns_the_locks(tmp_path, case, monkeypatch):
    path = os.environ.get("LDM_OFFICE_GROUP_RECEIPT_SOURCE")
    if not path:
        pytest.skip("requires pinned group-capable office source")
    data = Path(path).with_name("dashboard_read.py").read_bytes()
    assert hashlib.sha256(data).hexdigest() == history.GROUP_READ_SHA
    dashboard_read = ModuleType("octop.infra.agents.dashboard_read")
    monkeypatch.setitem(sys.modules, dashboard_read.__name__, dashboard_read)
    exec(data, dashboard_read.__dict__)

    rc = ModuleType("scene_lock")
    exec(history.build_query_overlay(Path(path).read_bytes()), rc.__dict__)
    binding = tmp_path / "binding"
    binding.write_bytes(b"registered")
    marker = tmp_path / "marker"
    marker.write_bytes(history.receipt_marker(SCOPE, binding.read_bytes()))
    owner = history.RegisteredHistory(SCOPE, marker, binding, binding.read_bytes())

    async def run():
        gate, thread = asyncio.Lock(), asyncio.Lock()
        observed, posted = [], []
        attempted = asyncio.Event()
        auth = Obj(user_id=1, agent_id="desk", thread_id="office", session_key="session", channel_type="dashboard")
        channel = Obj(channel_type="dashboard", get_debounce_key=lambda _: "session")

        async def session(_channel, _key, do):
            async with gate:
                return await do()

        async def push(actor, frame):
            assert thread.locked() and gate.locked()
            attempted.set()
            if case == "socket_error":
                raise OSError("offline")
            if case == "socket_busy":
                await asyncio.Event().wait()
            observed.append((actor, frame))

        async def persist(receipt, text):
            assert thread.locked() and gate.locked()
            posted.append((receipt.message, text))

        rc._OriginalPowerReceipt._deliver = persist
        gw = Obj(channel_manager=Obj(get_channel=lambda _: channel, run_in_session=session),
                 dashboard_channel_id="dash", require_session=lambda *_: auth, notify_dashboard_push=AsyncMock(),
                 ws_hub=Obj(push_to_user=push))
        repo, rows = projection()
        if case == "projected_input":
            rows.append(Obj(seq=7, message_id="next", role="human"))
        if case == "bad_projection":
            rows[-1].message_json = "{}"
        saver = Obj(codec=Obj(), _office_history_sha=history.CHECKPOINT_SHA)
        harness = Obj(_checkpointer_instance=Obj(_checkpointer=saver))
        manager = Obj(get_agent=lambda _: harness, _thread_execution_locks={("desk", "office"): thread},
                      _thread_execution_lock=lambda *_: thread, office_receipt_history=owner,
                      _repos=Obj(thread_message_repo=repo), employee_resources=Obj(authorize=AsyncMock()))

        def check(repos, *scope):
            assert scope == SCOPE and repos is manager._repos
            if case == "revoked_during_check":
                marker.write_bytes(b"revoked")
            return case != "denied"

        monkeypatch.setattr(dashboard_read, "_authorized", check)
        result = asyncio.get_running_loop().create_future()
        async with gate, thread:
            item = rc.DashboardPowerReceipt(manager, gw, *SCOPE, "request")
            assert item.offer("request", "筒灯", False, result, allow_queries=True,
                              scene=None if case == "not_scene" else ("下班离场", 15))
        meter = owner._history
        from langchain_core.messages import AIMessage, HumanMessage
        from langgraph.checkpoint.serde import jsonplus as jp

        codec = jp.JsonPlusSerializer()
        messages = [HumanMessage(content="p" * history.MIN_BYTES), AIMessage(content="ack")]
        data = codec.dumps_typed({"channel_values": {"messages": jp._DeltaSnapshot(messages)}})

        def fetch():
            with meter.reading({"configurable": {"thread_id": "office"}}, ["messages"]):
                return meter.decode(codec, data)["channel_values"]["messages"].value

        async with gate, thread:
            if case != "no_followup":
                rc.DashboardPowerReceipt(manager, gw, *SCOPE, "next")
            assert fetch() == messages
            if case == "new_turn":
                rc.DashboardPowerReceipt(manager, gw, *SCOPE, "another")
            if case == "old_session":
                auth.session_key = "changed"
            if case == "changed_marker":
                marker.unlink()
            if case == "changed_binding":
                binding.write_bytes(b"modified")
            if case == "other_graph":
                manager._thread_execution_locks[("desk", "office")] = asyncio.Lock()
            if case == "cancelled_worker":
                result.cancel()
            else:
                result.set_result(case != "not_verified")
            if case in ("busy", "projected_input", "socket_error", "socket_busy"):
                await asyncio.wait_for(attempted.wait(), 1.0)
            elif case != "released_before_delay":
                await asyncio.sleep(.105)
            if case in ("busy", "projected_input"):
                async with asyncio.timeout(1):
                    while not (meter._slot and meter._slot[3]):
                        await asyncio.sleep(.005)
            assert not posted
        delivery = asyncio.gather(*rc._deliveries)
        if case == "cancelled_worker":
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(delivery, 1.0)
        else:
            await asyncio.wait_for(delivery, 1.0)
        await asyncio.sleep(0)
        if case in ("busy", "projected_input"):
            assert observed == [(1, {"type": "office_scene_readback", "agent_id": "desk",
                                     "thread_id": "office", "message_id": "request",
                                     "scene": "下班离场", "verified_targets": 15})]
            assert item._times["scene_progress"] <= item._times["session_lock"]
            manager.employee_resources.authorize.assert_awaited_once_with(1, "desk", prepared=True)
        else:
            assert observed == []
        if case in ("busy", "projected_input"):
            assert meter.submissions == 1
            assert isinstance(meter._slot[3][1], history._PackedAppend)
            first = fetch()
            assert first == messages and len(meter._slot[3]) == 1
            first[0].content = "edited"
            second = fetch()
            assert second == messages and meter.hits == 2 and first[0] is not second[0]
        else:
            assert meter.submissions == 0
        assert len(posted) == (0 if case == "cancelled_worker" else 1)
        if case in ("busy", "socket_error", "socket_busy"):
            assert "15/15" in posted[0][1]
        owner.close()
    asyncio.run(run())


@pytest.mark.parametrize("event", [
    "consumed", "session_lock", "next_turn", "detached", "new_read",
    "revoked", "expired", "unchanged", "prepared", "busy", "failed",
])
def test_queued_scene_work_cannot_follow_another_turn(tmp_path, monkeypatch, event):
    from langchain_core.messages import HumanMessage
    from langgraph.checkpoint.serde import jsonplus as jp

    binding, marker = tmp_path / "binding", tmp_path / "marker"
    binding.write_bytes(b"active")
    marker.write_bytes(history.receipt_marker(SCOPE, binding.read_bytes()))
    owner = history.RegisteredHistory(SCOPE, marker, binding, binding.read_bytes())

    async def run():
        clock = [0.0]
        h = history.ReceiptPairHistory("office", clock=lambda: clock[0])
        h.use_when = owner._still_registered
        owner._history = h
        owner._codec = Obj(office_history=h)
        h._foreground, h.previous_turn, h._registration = object(), object(), object()
        codec = jp.JsonPlusSerializer()
        messages = [HumanMessage(content="m" * history.MIN_BYTES)]
        data = codec.dumps_typed({"channel_values": {"messages": jp._DeltaSnapshot(messages)}})
        lock = asyncio.Lock()
        manager = Obj(_thread_execution_locks={("desk", "office"): lock})
        item = Obj(actor=1, agent="desk", thread="office", session="session", model="model",
                   _times={}, _history_turn=h.previous_turn, _history_registration=h._registration,
                   manager=manager, _session=lambda: object())

        def fetch():
            with h.reading({"configurable": {"thread_id": "office"}}, ["messages"]):
                assert h.decode(codec, data)["channel_values"]["messages"].value == messages

        scheduled = []
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(loop, "run_in_executor", lambda pool, work: scheduled.append(work))
        async with lock:
            h.followup = lock, h._generation
            fetch()
            if event == "unchanged":
                h.followup = lock, h._generation
            if event == "prepared":
                assert h.prepare(lambda: True)
            if event == "busy":
                h._busy = True
            owner._prepare_queued_scene(item)
            owner._prepare_queued_scene(item)
            if event in ("unchanged", "prepared", "busy"):
                assert not scheduled and h.submissions == 0
                return
            assert len(scheduled) == h.submissions == 1
            if event == "session_lock":
                item._queued_stop.set()
            elif event == "next_turn":
                h._foreground = object()
            elif event == "detached":
                owner.close()
            elif event == "new_read":
                fetch()
            elif event == "revoked":
                marker.unlink()
            elif event == "expired":
                clock[0] += .5
            elif event == "failed":
                monkeypatch.setattr(h, "prepare_queued", Mock(side_effect=ValueError("fixture")))
            scheduled.pop()()
            assert lock.locked()
        fetch()
        fetch()
        fetch()
        assert h.hits == (2 if event == "consumed" else 0)
        owner.close()

    asyncio.run(run())
