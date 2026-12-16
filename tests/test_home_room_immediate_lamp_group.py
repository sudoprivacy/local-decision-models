"""The intent and membership scores share a batch but not their model inputs."""

import pytest

from home_room_selection import (
    group_device_class_question, immediate_power_question, select_power_group,
    uniform_power_question, verify_single_lamp_scope,
)


def roster():
    return {"devices": [{"label": key, "product_type": 3, "display_name": name}
                        for key, name in (("A", "边灯1"), ("B", "边灯2"), ("C", "读书灯"))]}


@pytest.mark.parametrize("raw", ["  所有灯都别打开。 ", "保留读书灯，其他灯请打开", "任意原话\n不含预设口令"])
@pytest.mark.parametrize(("scope", "now", "outcome"), [
    ("exact", "yes", "turn_on"), ("different", "yes", "clarify"),
    ("exact", "no", "hold"), ("different", "no", "hold"),
])
def test_membership_and_immediacy_are_both_required(raw, scope, now, outcome):
    batches = []

    def pair(first, second):
        batches.append((first, second))
        if len(batches) == 1:
            assert first == group_device_class_question(raw)
            assert second == uniform_power_question(raw)
            return iter(("lamp", "turn_on")), 2
        assert second == immediate_power_question(raw)
        assert second[0] == {"员工原话": raw}
        assert first[0]["员工原话"] == raw
        assert first[0]["将被操作的全部设备"] == ["边灯1", "边灯2"]
        assert first[0]["其余会保持原状的灯"] == ["读书灯"]
        return iter((scope, now)), 7

    def members(text, names, *, direction):
        assert text == raw and names == ["边灯1", "边灯2", "读书灯"]
        return [direction()] * 2 + ["preserve"], 4

    result = select_power_group(raw, roster(), lambda *_: pytest.fail("unexpected serial score"),
                                member_batch=members, review_all_lamps=True, direction_pair=pair,
                                use_member_direction=True)
    assert len(batches) == 2
    assert result["inference_ms"] == 13
    assert result["action"] == outcome
    if outcome == "turn_on":
        assert result["members"] == ["A", "B"]
    else:
        assert "members" not in result and "group" not in result


@pytest.mark.parametrize("intent", ["no", "yes", None, "unknown"])
def test_reclassified_group_cannot_skip_intent_check(intent):
    text = "一条未见过的请求"

    def agree_on_class(inputs, question, choices):
        assert "lamp" in choices
        return "lamp", 5

    def review(first, second):
        assert "exact" in first[2]
        assert second == immediate_power_question(text)
        return iter(("exact", intent)), 8

    def run():
        return verify_single_lamp_scope(text, roster(), agree_on_class,
                                        lambda *_: (["turn_off", "turn_off", "preserve"], 4),
                                        "A", "turn_off", 3, review_pair=review)
    if intent not in ("yes", "no"):
        with pytest.raises(ValueError, match="intent"):
            run()
    else:
        r = run()
        assert r["action"] == ("turn_off" if intent == "yes" else "hold")
        assert ("members" in r) is (intent == "yes")
        assert r["inference_ms"] == 20
