"""Synthetic timings and role markers only."""
import pytest
from audit_lamp_group_latency import route, summarize


def sample():
    return [
        {"ix": i, "mode": True, "expected": "turn_on" if i < 100 else "stay",
         "wall": 1902 + i, "exact": i < 99, "target": True, "write": i < 100,
         "op": "turn_on" if i < 99 else "turn_off", "trace": [["purpose", "operate"], ["partition", 2]]}
        for i in range(192)
    ]


def test_stratify_by_actual_path():
    assert route([["purpose", "hold"], ["purpose", False]]) == "other_purpose"
    assert route([["purpose", "operate"], ["single", False]]) == "no_group_review"
    assert route([["purpose", "operate"], ["partition", 2, 3]]) == "direct_group"
    rows = sample()
    rows[99]["trace"].insert(1, ["member", ["only"]])
    report = summarize(rows + [dict(rows[0], mode=False)])
    assert report["all"] == {"requests": 100, "correct": 99, "wrong_action": 1, "over_2s": 1,
                             "median_ms": 1951.5, "p95_ms": 1996}
    assert report["single_then_group"]["wrong_action"] == 1
    assert report["direct_group"]["requests"] == 99


def test_detect_early_review_from_captured_votes_even_if_single_direction_is_present():
    early = [["purpose", "operate"], ["default", [False, "group", "lamp"]], ["member", ["only"]]]
    assert route(early) == "early_members_only"
    assert route(early + [["single", "turn_on"], ["partition", 2]]) == "early_members_then_group"
    late = [["purpose", "operate"], ["default", [False, "other"]], ["single", "lamp"]]
    assert route(late + [["member", ["only"]], ["partition", 2]]) == "single_then_group"
    primary = [["purpose", "operate"], ["default", [True, "group", "lamp"]], ["partition", 2]]
    assert route(primary) == "direct_group"
    with pytest.raises(ValueError):
        route(early[:-1] + [["single", "lamp"], ["member", ["only"]]])
    with pytest.raises(ValueError):
        route(early[:-1] + [["partition", 2]])
    with pytest.raises(ValueError):
        route(early[:2] + early[1:])


@pytest.mark.parametrize("change", [
    {"wall": float("nan")}, {"mode": False}, {"ix": 2}, {"target": False}, {"write": False},
    {"trace": [["member", []]]}, {"trace": [["purpose", "hold"], ["partition", 2]]},
    {"trace": [["purpose", "operate"], ["partition", 2], ["member", []]]},
])
def test_refuse_ambiguous_input(change):
    rows = sample()
    rows[0].update(change)
    with pytest.raises(ValueError):
        summarize(rows)
