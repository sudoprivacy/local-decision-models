"""A partial room opinion must survive independent, input-bound checks."""

import json
from copy import deepcopy

import pytest

from ldm.mentor import nine_wire as wire
from ldm.mentor.comparison import compare_turn, render_comparison
from ldm.mentor.power_selection import review_single
from ldm.mentor.preview import preview
from ldm.mentor.privacy import Context
from ldm.mentor.web import guarded_preview, render

TEXT = "请打开灯带1，射灯保持原状"
BASE = dict(model=wire.MODEL, mode="advice", executed=False, inference_ms=1)


class Calls:
    def __init__(self, text=TEXT):
        self.text = text
        self.calls = []
        self.primary = {"target": wire.LAMPS["灯带1"], "action": "clarify"}
        self.purpose = {"purpose": "operate", "operation": "named_power"}
        self.change = {}
        self.room = wire.synthetic_room(text)
        self.room["devices"][3]["state"]["power"] = False
        self.votes = 0

    def score(self, kind, data, raw):
        assert raw == self.text
        self.calls.append((kind, data))
        if kind == "scene.catalog":
            return BASE | {"action": "delegate"}
        if kind == "room.lamp_goals":
            return BASE | {"observed_at": data["observed_at"]} | self.primary
        if kind == "request.purpose":
            assert data == {}
            return BASE | self.purpose
        assert kind == "lamp.observation"
        name = data["lamp_name"]
        state = next(row["state"] for row in self.room["devices"] if row["display_name"] == name)
        assert data == {"lamp_name": name, "power": state["power"], "online": True}
        action = "turn_on" if name == "灯带1" else "keep"
        row = dict(lamp_name=name, power_before=state["power"], model_action=action)
        return BASE | row | self.change.get(name, {})

    def probe(self, kind, data):
        if kind == "teacher":
            first, second = data["targets"]
            return json.dumps(
                {
                    "request_id": data["request_id"],
                    "steps": [{"target": first, "action": "on", "value": None}],
                    "preserve": [second],
                }
            )
        assert data == self.text
        if kind == "power_check":
            self.votes += 1
            return {"target": "灯带1", "power": True}
        assert kind == "nine"
        return wire.run(data, self.score, room_factory=lambda _: self.room)


def test_targeted_abstention_keeps_original_and_requires_both_votes():
    c = Calls()
    out = guarded_preview(TEXT, probe=c.probe)
    assert [name for name, _ in c.calls] == [
        "scene.catalog",
        "room.lamp_goals",
        "request.purpose",
        "lamp.observation",
        "lamp.observation",
    ]
    assert c.votes == 1
    assert out["9B"]["动作"] == "clarify" and out["9B"]["候选"] is None
    assert out["9B"]["逐灯复核"] == {"灯带1": "turn_on", "射灯": "keep"}
    assert "打开灯带1，射灯保持不变" in render(out)
    assert "9B 逐灯复核" in render(out) and "30B 单灯复核" in render(out)
    assert out["实物写入"] is out["云端调用"] is False


def test_already_on_can_explain_a_stop_but_never_authorize_a_command():
    c = Calls()
    c.room["devices"][0]["state"]["power"] = True
    c.change["灯带1"] = {"model_action": "keep"}
    out = guarded_preview(TEXT, probe=c.probe)
    assert c.votes == 1
    assert out["计划"] is None and out["结果"] == "already_on"
    assert "已经开启，无需重复开灯" in render(out)
    with pytest.raises(ValueError, match="unconfirmed_roles"):
        review_single(preview(TEXT, probe=c.probe), TEXT, lambda _: pytest.fail("no write vote"))


def test_already_off_explanation_needs_local_agreement():
    c = Calls("请关闭灯带1，射灯保持原状")
    c.change["灯带1"] = {"model_action": "keep"}

    def probe(kind, data):
        if kind == "power_check":
            return {"target": "灯带1", "power": False}
        if kind == "teacher":
            reply = json.loads(c.probe(kind, data))
            reply["steps"][0]["action"] = "off"
            return json.dumps(reply)
        return c.probe(kind, data)

    out = guarded_preview(c.text, probe=probe)
    assert out["计划"] is None and out["结果"] == "already_off"
    assert "已经关闭，无需重复关灯" in render(out)


def test_per_lamp_decisions_without_the_original_target_cannot_authorize():
    c = Calls()
    result = preview(TEXT, probe=c.probe)
    del result["9B"]["待确认目标"]
    with pytest.raises(ValueError, match="unconfirmed_roles"):
        review_single(result, TEXT, lambda _: pytest.fail("no write vote"))


@pytest.mark.parametrize(
    "vote,reason",
    [
        ({"reason": "unknown_location"}, "unknown_location"),
        ({"target": "灯带1", "power": 1}, "power_scope"),
        ({"target": "灯带1", "power": False}, "power_scope"),
        ({"target": "射灯", "power": True}, "power_scope"),
        (None, "power_scope"),
    ],
)
def test_already_matching_state_does_not_bypass_scope_or_egress(vote, reason):
    c = Calls()
    c.room["devices"][0]["state"]["power"] = True
    c.change["灯带1"] = {"model_action": "keep"}
    ctx = Context("actor", "session", "synthetic", wire.LAMPS, True, False)
    out = compare_turn(
        TEXT,
        probe=lambda kind, data: vote if kind == "power_check" else c.probe(kind, data),
        context=lambda: ctx,
        adapter=None,
        start_gate=lambda: pytest.fail("must not egress"),
        plan_local=guarded_preview,
    )
    assert out["plan"] is None and out["reason"] == reason
    assert "无需重复" not in render_comparison(out)


@pytest.mark.parametrize("action", ["turn_on", "turn_off", "hold", "future_rule", "read", "keep"])
def test_no_added_round_trips_for_definite_decisions(action):
    c = Calls()
    c.primary["action"] = action
    out = guarded_preview(TEXT, probe=c.probe)
    assert len(c.calls) == 2 and "逐灯复核" not in out["9B"]
    if action != "turn_on":
        assert out["计划"] is None


@pytest.mark.parametrize(
    "change",
    [
        {"purpose": "hold"},
        {"purpose": "rule"},
        {"operation": "unsupported"},
        {"operation": "primary_on"},
        {"executed": True},
        {"mode": "write"},
        {"inference_ms": True},
        {"model": "other"},
    ],
)
def test_purpose_must_be_verified_before_rescoring(change):
    c = Calls()
    c.purpose.update(change)
    out = guarded_preview(TEXT, probe=c.probe)
    assert out["计划"] is None and len(c.calls) == 3 and not c.votes
    assert "9B 逐灯复核" not in render(out)


@pytest.mark.parametrize(
    "name,change",
    [
        ("灯带1", {"power_before": 0}),
        ("灯带1", {"lamp_name": "灯带2"}),
        ("灯带1", {"model_action": "turn_off"}),
        ("灯带1", {"model_action": "keep"}),
        ("射灯", {"model_action": "turn_on"}),
        ("射灯", {"model_action": "unsupported"}),
        ("射灯", {"model_action": "read"}),
        ("射灯", {"power_before": True}),
        ("射灯", {"executed": 0}),
    ],
)
def test_disagreement_on_either_lamp_blocks_before_external_comparison(name, change):
    c = Calls()
    c.change[name] = change
    ctx = Context("actor", "session", "synthetic", wire.LAMPS, True, False)
    out = compare_turn(
        TEXT,
        probe=c.probe,
        context=lambda: ctx,
        adapter=None,
        start_gate=lambda: pytest.fail("not eligible"),
        plan_local=guarded_preview,
    )
    assert out["plan"] is None and not c.votes
    assert "打开灯带1" not in render_comparison(out)


@pytest.mark.parametrize("bad", ["offline", "duplicate", "alias", "power", "type"])
def test_never_assume_a_lamp_identity_or_state(bad):
    c = Calls()
    row = c.room["devices"][3]
    if bad == "duplicate":
        c.room["devices"].append(deepcopy(row))
    elif bad == "alias":
        row["label"] = wire.LAMPS["筒灯"]
    elif bad == "power":
        row["state"]["power"] = 0
    elif bad == "type":
        row["product_type"] = 13
    else:
        row["online"] = False
    assert guarded_preview(TEXT, probe=c.probe)["计划"] is None
    assert len(c.calls) == 2 and not c.votes


@pytest.mark.parametrize(
    "patch",
    [
        {"target": "group"},
        {"target": wire.LAMPS["筒灯"]},
        {"request_purpose": "rule"},
        {"members": []},
        {"room_brightness": {}},
        {"room_kelvin": {}},
        {"same_lamp_open": True},
    ],
)
def test_no_reinterpretation_of_another_scope(patch):
    c = Calls()
    c.primary.update(patch)
    assert guarded_preview(TEXT, probe=c.probe)["结果"] == "unconfirmed_roles"
    assert len(c.calls) == 2 and not c.votes
