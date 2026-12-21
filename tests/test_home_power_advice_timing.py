"""The speed of a partial or refused action must not improve the success median."""

import pytest
from home_power_advice_timing import summarize_power_advice


def group(*members):
    return {"executed": False, "target": "group", "action": "turn_on", "members": list(members)}


def test_only_the_full_request_is_timed_as_success():
    expected = ["silver", "gold"]
    rows = [
        ("turn_on", expected, group("gold", "silver"), 500),
        ("turn_on", expected, group("silver", "gold"), 700),
        ("turn_on", expected, group("silver"), 22),
        ("turn_on", expected, group("gold", "silver", "red"), 11),
        ("turn_on", expected, group("red", "gold"), 13),
        ("turn_off", expected, group("gold", "silver"), 14),
        ("turn_on", expected, {"action": "clarify", "executed": False}, 12),
        ("turn_on", expected, {"action": "read", "executed": False}, 10),
    ]
    summary = summarize_power_advice(iter(rows))
    assert summary["exact"] == {"count": 2, "median_ms": 600, "p90_ms": 700}
    assert set(summary) == {
        "exact",
        "missing",
        "extra",
        "different_targets",
        "wrong_direction",
        "clarify",
        "no_power_plan",
    }
    assert sum(item["count"] for item in summary.values()) == len(rows)
    assert "gold" not in str(summary)


def test_single_lamp_target_shape():
    reply = {"action": "turn_off", "target": "lamp1", "executed": False}
    assert "exact" in summarize_power_advice([("turn_off", ["lamp1"], reply, 10)])
    assert "wrong_target_type" in summarize_power_advice([("turn_on", ["lamp1"], group("lamp1"), 10)])
    assert "missing" in summarize_power_advice([("turn_off", ["lamp1", "lamp2"], reply, 10)])


@pytest.mark.parametrize("ms", [True, None, -1, "50", float("nan"), float("inf")])
def test_invalid_time(ms):
    with pytest.raises(ValueError):
        summarize_power_advice([("turn_on", ["a", "b"], group("a", "b"), ms)])


@pytest.mark.parametrize(
    "reply",
    [
        group("a", "a"),
        group(),
        group("a", ""),
        group("a", None),
        dict(group("a", "b"), target="a"),
        dict(group("a", "b"), action=""),
        dict(group("a", "b"), executed=True),
        dict(group("a", "b"), executed=None),
        {"target": "a", "action": "turn_on"},
    ],
)
def test_reject_invalid_or_unverified_records(reply):
    with pytest.raises(ValueError):
        summarize_power_advice([("turn_on", ["a", "b"], reply, 20)])


def test_missing_or_repeated_expected_targets_are_invalid():
    with pytest.raises(ValueError):
        summarize_power_advice([])
    for value in ("a", [], ["a", "a"]):
        with pytest.raises(ValueError):
            summarize_power_advice([("turn_on", value, group("a"), 10)])
