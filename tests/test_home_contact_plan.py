import json

import pytest

from home_contact_plan import OPTIONS, contact_plan_question, contact_plan_result
from home_contact_plan_training import prepare


def test_contact_plan_resolves_only_the_selected_family():
    room = {"devices": [
        {"label": "甲", "display_name": "窗边面板", "product_type": 13, "online": True,
         "state": {"channel_power": {"2": False, "1": True}}},
        {"label": "乙", "product_type": 7, "online": True, "state": {"channel_power": {"1": False}}},
    ]}
    raw = "  帮我把它们合上  "
    inputs, _, choices = contact_plan_question(raw, room)
    assert inputs["员工原话"] == raw
    assert inputs["登记的触点设备"]["墙面开关面板"] == [{"设备": "窗边面板", "路号": ["1", "2"]}]
    assert choices is OPTIONS
    assert contact_plan_result("panel_close", room) == {
        "target": "group", "action": "close_contact", "group": "全部开关面板", "members": ["甲"]}
    for code in ("partial", "compound", "unspecified", "other"):
        assert contact_plan_result(code, room) is None
    assert contact_plan_result("relay_open", {"devices": room["devices"][:1]}) is None
    with pytest.raises(ValueError):
        contact_plan_result("all", room)
    room["devices"][1]["online"] = False
    assert contact_plan_question(raw, room)[0]["登记的触点设备"]["双路继电器"][0]["路号"] is None
    assert contact_plan_result("relay_close", room) is None
    assert contact_plan_result("panel_open", room)["members"] == ["甲"]


def test_contact_plan_training_uses_disjoint_raw_text(tmp_path):
    held = tmp_path / "held.private.json"
    held.write_text(json.dumps([["fixed", "我想保留其他设备的状态", 0, "other"]]))
    prepare(tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "data/train.jsonl").read_bytes().splitlines()]
    assert len({json.loads(row["state"])["员工原话"] for row in rows}) == len(rows) == 320
    assert json.loads((tmp_path / "design.json").read_bytes())["classes"] == dict.fromkeys(OPTIONS, 40)
    held.write_text(json.dumps([["fixed", json.loads(rows[0]["state"])["员工原话"], 0, "other"]]))
    with pytest.raises(ValueError, match="frozen evaluation"):
        prepare(tmp_path)


@pytest.mark.parametrize(("votes", "fallback_action", "expected"), [
    (["panel_close", "panel_close"], None, "close_contact"),
    (["panel_close", "relay_close"], "close_contact", "clarify"),
    (["partial", "partial"], "read", "read"),
    (["other", "other"], "turn_off", "turn_off"),
])
def test_original_request_and_registered_scope_require_matching_scores(votes, fallback_action, expected):
    from home_contact_plan import review_contact_plan

    text = "  我刚才说的那一组  "
    row = {"label": "开关面板1", "online": True, "product_type": 13, "state": {"channel_power": {"1": False}}}
    room = {"devices": [row]}

    def score(specs, role):
        forward, reverse = specs
        assert role == "contact" and forward[0]["员工原话"] == text
        assert forward[:2] == reverse[:2] and list(forward[2]) == list(reversed(reverse[2]))
        return iter(votes), 13

    def fallback(raw, snapshot):
        assert fallback_action is not None and raw == text and snapshot is room
        return {"target": "group" if fallback_action == "close_contact" else "屋内设备",
                "action": fallback_action, "inference_ms": 7}

    result = review_contact_plan(text, room, score, fallback)
    assert result["action"] == expected
    assert result["inference_ms"] == (13 if fallback_action is None else 20)
