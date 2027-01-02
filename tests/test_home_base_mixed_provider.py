"""Check both sides of the private review boundary, without networking."""

import importlib
import json
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path

import pytest

from ldm.mentor import native_power, office_preview, room_client

TEXT = "把射灯亮度改成60%，顺便关掉筒灯"


@pytest.fixture
def case(tmp_path, monkeypatch):
    return make_case(tmp_path, monkeypatch)


def make_case(tmp_path, monkeypatch, text=TEXT):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    provider = importlib.import_module("home_base_mixed_provider")
    svc = provider.service
    path = tmp_path / "fixture.json"
    path.write_bytes(room_client.catalog_bytes())
    kit, pin = "a" * 64, svc.sha(path.read_bytes())
    snap = datetime.now(UTC).isoformat()
    raw = dict(
        schema=native_power.SCHEMA,
        text=text,
        observed_at=snap,
        request_id="d" * 32,
        lamps={name: [True, 70, 3000] for name in provider.nine_wire.LAMPS},
        mixed_plan=dict(kit=kit, catalog=pin, labels=dict(provider.nine_wire.LAMPS)),
    )
    steps = [dict(device="筒灯", operation="off"), dict(device="射灯", operation="brightness", value=60)]
    plan = dict(
        schema="home.turn.experiment.v1",
        mode="advice",
        route="write",
        executed=False,
        inference_ms=72,
        request_binding="d" * 64,
        preserve=[],
        steps=steps,
    )
    calls = []
    q = svc.packet(kit, pin, text, **provider.FLAGS)

    def ask(text):
        calls.append(text)
        return q, dict(
            schema=q["schema"],
            plan=plan,
            cloud=False,
            scheduled=False,
            planner_ms=75,
            batches=1,
            scope_batches=0,
            binding=svc.wire.digest([q, plan, 75, 1, 0]),
        )

    review = provider.reviewer(source=path, kit_pin=kit, catalog_pin=pin, ask=ask)
    return raw, review, plan, calls, path, q


def pipe(raw, review, preview=None):
    sink = BytesIO()
    office_preview.serve(BytesIO(json.dumps(raw).encode() + b"\n"), sink, room_preview=preview, mixed=review)
    return json.loads(sink.getvalue())


@pytest.mark.parametrize("action", ["on", "off"])
@pytest.mark.parametrize("contract", [None, "home.room.mixed.v2", "home.room.mixed.v3"])
def test_only_new_lighting_contract_emits_two_powers(tmp_path, monkeypatch, action, contract):
    text = "关闭筒灯，" + ("打开" if action == "on" else "关闭") + "射灯"
    raw, review, plan, calls, _, _ = make_case(tmp_path, monkeypatch, text)
    if contract:
        raw["mixed_plan"]["contract"] = contract
    plan["steps"][1] = dict(device="射灯", operation=action)
    answer = pipe(raw, review)
    assert calls == [text]
    assert answer["executed"] is False and answer["binding"] == native_power._binding(raw)
    proof = answer["evidence"]
    if contract == "home.room.mixed.v3":
        assert proof["source"] == contract and proof["steps"] == plan["steps"] and not proof["preserve"]
    else:
        assert proof["reason"] == "ineligible" and "steps" not in proof


@pytest.mark.parametrize(
    "text",
    ["明天打开射灯，关闭筒灯", "等十秒打开射灯，关闭筒灯", "打开射灯，关闭筒灯和灯带1", "打开射灯"],
)
def test_lighting_never_offers_an_unbound_subset(tmp_path, monkeypatch, text):
    raw, review, plan, _, _, _ = make_case(tmp_path, monkeypatch, text)
    raw["mixed_plan"]["contract"] = "home.room.mixed.v3"
    plan["steps"][1] = dict(device="射灯", operation="on")
    if text.startswith("明天"):
        plan.update(route="mentor", steps=[])
    reply = pipe(raw, review)
    assert "steps" not in reply.get("evidence", {})
    assert reply.get("error") == "unavailable" or reply["evidence"]["reason"] == "ineligible"


def test_full_decision_preserves_both_roles_and_raw_text(case):
    raw, review, plan, calls, _, _ = case
    answer = pipe(raw, review)
    assert calls == [TEXT] and answer["binding"] == native_power._binding(raw)
    assert answer["request_id"] == raw["request_id"] and answer["observed_at"] == raw["observed_at"]
    assert answer["evidence"]["steps"] == plan["steps"]
    assert answer["executed"] is False and answer["review"] is None


def test_v2_both_actions_still_need_explicit_empty_preservation(case):
    raw, review, plan, calls, _, _ = case
    raw["mixed_plan"]["contract"] = "home.room.mixed.v2"
    evidence = pipe(raw, review)["evidence"]
    assert calls == [TEXT] and evidence["source"] == "home.room.mixed.v2"
    assert evidence["preserve"] == [] and evidence["steps"] == plan["steps"]


@pytest.mark.parametrize("fault", [None, "v1", "missing", "same", "extra", "other", "unknown"])
def test_v2_protection_is_a_constraint_not_a_second_operation(tmp_path, monkeypatch, fault):
    text = "把射灯亮度改成60%，筒灯保持不变"
    raw, review, plan, calls, _, _ = make_case(tmp_path, monkeypatch, text)
    if fault != "v1":
        raw["mixed_plan"]["contract"] = "unknown" if fault == "unknown" else "home.room.mixed.v2"
    plan["steps"].pop(0)
    plan["preserve"] = {"missing": [], "same": ["射灯"], "extra": ["筒灯", "灯带1"], "other": ["灯带1"]}.get(
        fault, ["筒灯"]
    )
    result = pipe(raw, review)
    assert calls == ([] if fault == "unknown" else [text])
    if fault:
        assert "steps" not in result.get("evidence", {})
        assert result.get("error") == "unavailable" or result["evidence"]["reason"] == "ineligible"
    else:
        assert result["binding"] == native_power._binding(raw) and not result["executed"]
        assert result["evidence"]["source"] == "home.room.mixed.v2"
        assert result["evidence"]["preserve"] == ["筒灯"]
        assert result["evidence"]["steps"] == plan["steps"]


@pytest.mark.parametrize(
    "fault",
    ["kit", "catalog", "label", "missing", "stale", "unknown", "opinion", "extra", "unset", "preview"],
)
def test_reject_before_contact(case, fault):
    raw, review, _, calls, _, _ = case
    if fault in ("kit", "catalog"):
        raw["mixed_plan"][fault] = "2" * 64
    elif fault == "label":
        raw["mixed_plan"]["labels"]["射灯"] = "色温灯2"
    elif fault == "missing":
        raw["lamps"].pop("射灯")
    elif fault == "stale":
        raw["observed_at"] = (datetime.now(UTC) - timedelta(seconds=6)).isoformat()
    elif fault == "unknown":
        raw["mixed_plan"]["target"] = "筒灯"
    elif fault == "opinion":
        raw["pair_only"] = True
    elif fault == "extra":
        raw["steps"] = []
    elif fault == "unset":
        review = None
    else:
        raw["synthetic_preview"] = True
    assert pipe(raw, review) == {"error": "unavailable"}
    assert calls == []


@pytest.mark.parametrize(
    "fault", ["text", "single", "extra", "wrong_device", "read", "changed_file", "wrong_session"]
)
def test_reject_unbound_or_incomplete_results(case, fault):
    raw, review, plan, calls, path, q = case
    if fault == "text":
        q["text"] = "关闭筒灯"
    elif fault == "single":
        plan["steps"].pop()
    elif fault == "extra":
        plan["steps"].append(dict(device="灯带1", operation="on"))
    elif fault == "wrong_device":
        plan["steps"][0]["device"] = "灯带1"
    elif fault == "read":
        plan.update(route="read", steps=[dict(device="筒灯", operation="status")])
    elif fault == "changed_file":
        path.write_bytes(path.read_bytes() + b" ")
    else:
        q["kit"] = "4" * 64
    answer = pipe(raw, review)
    assert answer == {"error": "unavailable"} or answer["evidence"] == dict(
        source="home.room.mixed.v1", reason="ineligible"
    )
    assert calls == [TEXT]


def test_demo_cannot_reach_employee_review(case):
    raw, review, _, calls, _, _ = case
    req = {k: raw[k] for k in ("schema", "text", "request_id")} | dict(synthetic_preview=True)
    answer = pipe(req, review, lambda text: "试用页面")
    assert answer["synthetic_preview"] and not answer["executed"] and not calls
