"""Contract of a committed plain-text tail on the employee notification socket."""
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
REQUEST = "9b7502cf-95a7-46a0-ad89-971b567caf7d"
TEXT = "已核实。"
BASE = 1798056000000


def sample(followup=False):
    from langchain_core.messages import AIMessage, HumanMessage, message_to_dict

    ids = ["head", REQUEST, "ack"]
    texts = ["previous", "开灯🙂", "网关已收令"]
    if followup:
        ids.extend(["next", "answer"])
        texts.extend(["有多亮", "21 lx"])
    ids.append("lamp-readback:" + REQUEST)
    texts.append(TEXT)
    rows, triple = [], []
    for i, (mid, text) in enumerate(zip(ids, texts, strict=True)):
        ctor = HumanMessage if i % 2 == 1 and i < len(ids) - 1 else AIMessage
        kwargs = {"checkpoint_ts": BASE + i}
        if i == 2:
            kwargs["office_power_ack_for"] = REQUEST
        item = ctor(id=mid, content=text, additional_kwargs=kwargs)
        rows.append(Obj(seq=10 + i, message_id=mid, role=item.type, message_json=json.dumps(message_to_dict(item))))
        triple.append([mid, BASE + i, text])
    repo = Obj(projection_status=Mock(return_value="ready"), page=Mock(return_value=(rows, True)),
               head=Mock(return_value=rows[-1].seq), append_if_ready=Mock(return_value=1))
    return repo, rows, triple[1:]


@pytest.mark.parametrize("followup", [False, True])
def test_payload_reconstructs_only_exact_text_and_contains_no_prompts(followup):
    pytest.importorskip("octop.api.routers.chat.serialize")
    repo, _, triple = sample(followup)
    out = history._committed_tail(repo, "office", REQUEST, TEXT)
    canonical = json.dumps(["head", triple], separators=(",", ":"), ensure_ascii=False)
    assert out == {"anchor": "head", "sha256": hashlib.sha256(canonical.encode()).hexdigest(),
                   "rows": [r[:2] for r in triple]}
    repo.page.assert_called_once_with("office", limit=8)
    assert not any(r[2] in json.dumps(out, ensure_ascii=False) for r in triple)


@pytest.mark.parametrize("followup", [False, True])
@pytest.mark.parametrize("case", [
    "ok", "gap", "duplicate", "role", "rich", "missing_marker", "ack", "malformed", "race",
])
def test_reconcile_preceding_plain_read_only(followup, case):
    pytest.importorskip("octop.api.routers.chat.serialize")
    from langchain_core.messages import AIMessage, HumanMessage, message_to_dict

    repo, rows, _ = sample(followup)
    direct = history._committed_tail(repo, "office", REQUEST, TEXT)
    question = HumanMessage(id="query", content="查一下照度", additional_kwargs={"checkpoint_ts": BASE - 1})
    answer = AIMessage(id="head", content="当前 21 lx", additional_kwargs={"checkpoint_ts": BASE},
                       response_metadata={"office_room_timing": {"dashboard_read_notice": 1}})
    if case == "missing_marker":
        answer.response_metadata.clear()
    if case == "ack":
        answer.additional_kwargs["office_power_ack_for"] = question.id
    if case == "rich":
        question.additional_kwargs["speaker_agent_id"] = "extra"
    rows[:1] = [Obj(seq=7 if case == "gap" else 8, message_id=REQUEST if case == "duplicate" else "prior"),
                Obj(seq=9, message_id=question.id, role="ai" if case == "role" else "human",
                    message_json=json.dumps(message_to_dict(question))),
                Obj(seq=10, message_id=answer.id, role="ai",
                    message_json="{" if case == "malformed" else json.dumps(message_to_dict(answer)))]
    if case == "race":
        repo.head.return_value += 1
    result = history._committed_tail(repo, "office", REQUEST, TEXT)
    if case == "race":
        assert result is None
        return
    if case == "ok":
        triple = [["query", BASE - 1, question.content], ["head", BASE, answer.content]]
        canonical = json.dumps(["prior", triple], separators=(",", ":"), ensure_ascii=False)
        assert result.pop("previous") == {
            "anchor": "prior", "sha256": hashlib.sha256(canonical.encode()).hexdigest(),
            "rows": [r[:2] for r in triple],
        }
    assert result == direct and result is not None


@pytest.mark.parametrize("case", [
    "gap", "duplicate", "wrong_owner", "wrong_text", "missing_anchor", "wrong_ack",
    "rebuild", "race", "changed_id", "time", "rich", "oversized", "wrong_role", "wrong_final",
])
def test_drift_falls_back_to_reload(case):
    pytest.importorskip("octop.api.routers.chat.serialize")
    repo, rows, _ = sample(True)
    msg = json.loads(rows[2].message_json)
    if case == "gap":
        rows[2].seq += 1
    elif case == "duplicate":
        rows[0].message_id = rows[2].message_id
    elif case == "wrong_owner":
        rows[1].message_id = "other"
    elif case == "missing_anchor":
        rows.pop(0)
    elif case == "wrong_ack":
        msg["data"]["additional_kwargs"]["office_power_ack_for"] = "different"
    elif case == "rebuild":
        repo.projection_status.side_effect = ["ready", "pending"]
    elif case == "race":
        repo.head.return_value += 1
    elif case == "changed_id":
        msg["data"]["id"] = "changed"
    elif case == "time":
        msg["data"]["additional_kwargs"].pop("checkpoint_ts")
    elif case == "rich":
        msg["data"]["additional_kwargs"]["speaker_agent_id"] = "another"
    elif case == "oversized":
        msg["data"]["content"] = "x" * 2049
    elif case == "wrong_role":
        rows[3].role = "ai"
    elif case == "wrong_final":
        rows[-1].message_id = "other"
    if case != "missing_anchor":
        rows[2].message_json = json.dumps(msg)
    assert history._committed_tail(repo, "office", REQUEST, "mismatch" if case == "wrong_text" else TEXT) is None


@pytest.mark.parametrize("case", [
    "ready", "projection_error", "skipped", "changed_session", "new_head", "binding", "storage_error",
    "binding_changed_during_read", "access_lost_during_read", "read_error",
])
def test_delivery_pushes_once_only_after_commit(monkeypatch, tmp_path, case):
    path = os.environ.get("LDM_OFFICE_GROUP_RECEIPT_SOURCE")
    if not path:
        pytest.skip("requires native office dashboard")
    from langchain_core.messages import messages_from_dict
    module = ModuleType("octop.infra.agents.dashboard_read")
    module._authorized = lambda *args: True
    monkeypatch.setitem(sys.modules, module.__name__, module)
    rc = ModuleType("committed")
    exec(history.build_query_overlay(Path(path).read_bytes()), rc.__dict__)
    binding = tmp_path / "binding"
    binding.write_bytes(b"registered")
    marker = tmp_path / "marker"
    marker.write_bytes(history.receipt_marker(SCOPE, binding.read_bytes()))
    repo, rows, _ = sample()
    owner = history.RegisteredHistory(SCOPE, marker, binding, binding.read_bytes())
    auth = Obj(user_id=1, agent_id="desk", thread_id="office", session_key="session", channel_type="dashboard")
    gw = Obj(require_session=lambda *_: auth, notify_dashboard_push=AsyncMock(), ws_hub=Obj(push_to_user=AsyncMock()))
    saver = Obj(codec=Obj(), _office_history_sha=history.CHECKPOINT_SHA)
    messages = messages_from_dict([json.loads(row.message_json) for row in rows[:-1]])
    harness = Obj(_checkpointer_instance=Obj(_checkpointer=saver),
                  _read_history_from_graph_state=AsyncMock(return_value=messages))
    manager = Obj(get_agent=lambda _: harness, office_receipt_history=owner,
                  _repos=Obj(thread_message_repo=repo), employee_resources=None, get_row=lambda _: Obj(name="Office"))

    async def append(thread, values):
        assert thread == "office" and len(values) == 1
        assert not gw.ws_hub.push_to_user.called and not gw.notify_dashboard_push.called
        if case == "storage_error":
            raise OSError("storage")
        if case == "binding":
            binding.write_bytes(b"changed")
        return values

    async def run():
        harness.aappend_messages = AsyncMock(side_effect=append)
        item = rc.DashboardPowerReceipt(manager, gw, *SCOPE, REQUEST)
        item._times = {}
        item._origin = 0
        if case == "skipped":
            repo.append_if_ready.return_value = 0
        elif case == "projection_error":
            repo.append_if_ready.side_effect = ValueError("projection")
        elif case == "changed_session":
            def reassigned(*args, **kwargs):
                auth.user_id = 2
                return rows, True
            repo.page.side_effect = reassigned
        elif case == "new_head":
            repo.head.return_value += 1
        elif case == "read_error":
            repo.page.side_effect = OSError("read failed")
        elif case in ("binding_changed_during_read", "access_lost_during_read"):
            def changed(*args, **kwargs):
                if case == "binding_changed_during_read":
                    binding.write_bytes(b"changed")
                else:
                    module._authorized.return_value = False
                return rows, True
            module._authorized = Mock(return_value=True)
            repo.page.side_effect = changed
        try:
            if case == "storage_error":
                with pytest.raises(OSError):
                    await item._deliver(TEXT)
            else:
                await item._deliver(TEXT)
            harness.aappend_messages.assert_awaited_once()
            assert getattr(item, "_delta_delivered", False) is (case == "ready")
            if case == "ready":
                gw.ws_hub.push_to_user.assert_awaited_once()
                actor, frame = gw.ws_hub.push_to_user.await_args.args
                assert actor == 1 and frame["type"] == "dashboard_push" and frame["text"] == TEXT
                assert frame["office_receipt"]["rows"][0][0] == REQUEST
                assert frame["agent_name"] == "Office" and frame["thread_id"] == "office"
                gw.notify_dashboard_push.assert_not_awaited()
            else:
                gw.ws_hub.push_to_user.assert_not_awaited()
                if case in ("changed_session", "storage_error", "access_lost_during_read"):
                    gw.notify_dashboard_push.assert_not_awaited()
                else:
                    gw.notify_dashboard_push.assert_awaited_once_with(auth, "desk", TEXT)
        finally:
            owner.close()
    asyncio.run(run())
