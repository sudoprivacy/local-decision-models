from pathlib import Path
from types import SimpleNamespace

import pytest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from home_lamp_preservation import review_preserved_light


def check(votes, *, before=False, other="墙灯", action="clarify", online=True):
    raw = "请打开工作灯，色温保留当前值。"
    advice = dict(mode="advice", model="home-decision-9b", observed_at="sample", executed=False,
                  action=action, target="clarify", inference_ms=100)
    devices = [dict(label="a", display_name="工作灯", product_type=3, online=online, state={"power": before}),
               dict(label="b", display_name=other, product_type=3, online=True, state={"power": False})]
    room = dict(observed_at="sample", devices=devices, lamp_kelvin_choices={"a": [4000]})

    def score(specs, role):
        assert role == "default" and len(specs) == 6
        for forward, alternate in zip(specs[:3], specs[3:], strict=True):
            assert forward[0]["员工原话"] == raw
            assert forward[:2] == alternate[:2]
            assert list(forward[2]) == list(reversed(alternate[2]))
        for spec, vote in zip(specs, votes, strict=True):
            assert vote in spec[2]
        return iter(votes), 50

    return review_preserved_light(SimpleNamespace(option_votes=score), raw, room, advice)


def test_verified_power_only_does_not_generate_a_property_write():
    votes = ["preserve", "a", "turn_on"] * 2
    result, cost = check(votes)
    assert cost == 50
    assert result["target"] == "a" and result["action"] == "turn_on"
    assert result["room_power_confirmation"] == {"target": "a", "before": False, "action": "turn_on"}
    assert not any(k in result for k in ("room_kelvin", "room_brightness", "same_lamp_open"))
    kept, _ = check(votes, before=True)
    assert kept["action"] == "keep" and "room_power_confirmation" not in kept


@pytest.mark.parametrize("second", [
    ["other", "a", "turn_on"], ["preserve", "b", "turn_on"], ["preserve", "a", "turn_off"],
    ["preserve", None, "turn_on"], ["preserve", "a", "unclear"],
])
def test_disagreement_leaves_the_original_clarification(second):
    assert check(["preserve", "a", "turn_on"] + second) == (None, 50)


def test_duplicate_display_names_cannot_supply_a_target():
    assert check([], other="工作灯") == (None, 0)


def test_existing_decisions_skip_the_review():
    assert check([], action="turn_on") == (None, 0)


def test_offline_device_is_absent_from_target_ballot():
    assert check(["preserve", None, "turn_on"] * 2, online=False) == (None, 50)
