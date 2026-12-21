"""Exercise the optional second-stage member ballot in the standard room selector."""

from unittest.mock import Mock

import pytest
from home_room_request_purpose import select_purpose_action

RAW = "  书桌那盏打开一下吧。  "
ROOM = {"observed_at": "2026-11-01T00:00:00Z", "devices": [
    {"label": label, "display_name": name, "product_type": 3, "online": True, "state": {"power": False}}
    for label, name in zip(("A", "B"), ("书桌灯", "落地灯"), strict=True)
]}


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize(("roles", "expected"), [
    (["turn_on", "preserve"], "turn_on"),
    (["turn_off", "preserve"], "clarify"),
    (["preserve", "turn_on"], "clarify"),
    (["turn_on", "unclear"], "clarify"),
    (["turn_on", "turn_on"], "clarify"),
])
def test_fallback_only_accepts_the_same_lamp_and_direction(enabled, roles, expected):
    votes = iter([False, "A", "turn_on", "mixed"])

    def choose(state, question, options):
        vote = next(votes)
        assert vote in options
        return vote, 3

    ordinary = Mock(return_value=(roles, 7))
    paired = Mock(return_value=(roles, 5))
    result = select_purpose_action(
        RAW, ROOM, [], None, choose, choose_purpose=Mock(return_value=("operate", 2)),
        ground_panel=True, member_batch=ordinary, use_member_direction=True,
        single_review_members=paired if enabled else None, mixed_group_class=True,
    )
    used, unused = (paired, ordinary) if enabled else (ordinary, paired)
    used.assert_called_once_with(RAW, ["书桌灯", "落地灯"])
    unused.assert_not_called()
    # Two inclusions must go to group review. A mixed class there cannot be sent.
    extra = 3 if roles == ["turn_on", "turn_on"] else 0
    assert result == {
        "action": expected, "target": "A" if expected == "turn_on" else "clarify",
        "inference_ms": 11 + (5 if enabled else 7) + extra,
    }


def test_group_direction_vote_is_not_scored_again():
    raw = "这两盏都开一下。"
    paired = Mock(side_effect=AssertionError("unexpected fallback ballot"))
    calls = []

    def ordinary(text, names, *, direction):
        assert text == raw and names == ["书桌灯", "落地灯"]
        calls.append("scope")
        return [direction()] * 2, 7

    def direction_pair(first, second):
        assert first[0]["员工原话"] == raw
        calls.append("pair")
        return ["lamp", "turn_on"], 9

    def choose(state, question, options):
        if True in options:
            return True, 5
        assert "exact" in options
        calls.append("verify")
        return "exact", 3

    result = select_purpose_action(
        raw, ROOM, [], None, choose, choose_purpose=Mock(return_value=("operate", 2)),
        member_batch=ordinary, use_member_direction=True, direction_pair=direction_pair,
        single_review_members=paired,
    )
    assert result["target"] == "group" and result["members"] == ["A", "B"]
    assert result["action"] == "turn_on" and result["inference_ms"] == 26
    assert calls == ["pair", "scope", "verify"]
    paired.assert_not_called()


@pytest.mark.parametrize("purpose", ["hold", "text", "rule"])
def test_passive_turn_never_touches_power_ballots(purpose):
    unexpected = Mock(side_effect=AssertionError("unexpected power score"))
    result = select_purpose_action(
        RAW, ROOM, [], None, unexpected, choose_purpose=Mock(return_value=(purpose, 2)),
        member_batch=unexpected, single_review_members=unexpected, use_member_direction=True,
    )
    assert result["inference_ms"] == 2 and result["action"] in ("hold", "text_request", "future_rule")
    unexpected.assert_not_called()
