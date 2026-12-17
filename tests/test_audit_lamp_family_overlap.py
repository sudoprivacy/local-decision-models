from copy import deepcopy

import pytest
from audit_lamp_family_overlap import audit, reviewed_extent_breakdown


def records():
    ballots, extents, controls = [], [], []
    for i, (tag, goal) in enumerate([("family", "turn_on"), ("other", "turn_on"), ("contrast", "no")]):
        base = dict(i=i, scene="synthetic", tag=tag, goal=goal)
        ballots.append(dict(base, answers=[True, True, "turn_on", "turn_on"], out=["turn_on"]))
        extents.append(dict(base, answers=["family", "family"], out="family"))
        controls.append(dict(base, out=["clarify", [], None], family=False, events=[]))
    return ballots, extents, controls


def test_recovered_trial_is_not_counted_as_live_and_contrasts_remain_visible():
    a, b, c = records()
    c[0].update(events=[{"confirmed": True}], family=True, out=["turn_on", ["a", "b"], "group"])
    before = deepcopy(c)
    assert audit(a, b, c) == {"total": 3, "requested": 1, "overlap": 3,
                              "right_scope_and_direction": 1, "false_suggestion": 2}
    assert c == before


def test_unanimity_does_not_replace_hold_or_correct_an_existing_power_error():
    a, b, c = records()
    c[0]["out"][0] = "turn_on"
    c[1]["out"][0] = "hold"
    b[2].update(answers=["family", "none"], out="none")
    assert audit(a, b, c) == {"total": 3, "requested": 1, "prior_incorrect_power": 1}


@pytest.mark.parametrize("defect", ["different_order", "direction", "missing", "scope", "review", "nonbool"])
def test_rejects_unreliable_comparisons(defect):
    a, b, c = records()
    if defect == "different_order":
        a.reverse()
    elif defect == "direction":
        a[0]["answers"][-1] = "turn_off"
    elif defect == "missing":
        c.pop()
    elif defect == "scope":
        b[1]["answers"][0] = "none"
    elif defect == "review":
        c[0].update(events=[{"confirmed": False}], family=True, out=["turn_on", ["a", "b"], "group"])
    else:
        a[0]["answers"][0] = 1
    with pytest.raises(ValueError):
        audit(a, b, c)


def proposal():
    a, b, c = records()
    event = dict(confirmed=True, direction="turn_on", before="turn_on", power="turn_on")
    for row in c[:2]:
        row.update(events=[event.copy()], family=True, out=["turn_on", ["a", "b"], "group"])
    return a, b, c


@pytest.mark.parametrize("votes,key", [
    (["family", "family"], "both"),
    (["family", "none"], "one_abstention"),
    (["none", "family"], "one_abstention"),
    (["none", "none"], "two_abstentions"),
    (["trio", "family"], "competing_extent"),
])
def test_two_orders_are_not_interchangeable_with_agreement(votes, key):
    a, b, c = proposal()
    b[0].update(answers=votes, out="family" if votes == ["family"] * 2 else "none")
    b[1].update(answers=["trio", "trio"], out="trio")
    assert reviewed_extent_breakdown(iter(a), iter(b), iter(c)) == {
        "reviewed": 2, key + "_correct": 1, "competing_extent_wrong": 1,
    }


def test_never_credits_a_later_veto_or_a_case_outside_the_branch():
    a, b, c = proposal()
    c[0].update(out=["clarify", [], None], family=False)
    c[1]["events"] = []
    assert reviewed_extent_breakdown(a, b, c) == {"reviewed": 1, "abstained": 1}


@pytest.mark.parametrize("defect", ["members", "stage", "unknown", "direction"])
def test_scope_audit_rejects_corrupt_evidence(defect):
    a, b, c = proposal()
    if defect == "members":
        c[0]["out"][1] = ["a", "a"]
    elif defect == "stage":
        c[0]["events"][0]["power"] = "clarify"
    elif defect == "unknown":
        b[0].update(answers=["family", "unknown"], out="none")
    else:
        c[0]["events"][0]["direction"] = "turn_off"
    with pytest.raises(ValueError):
        reviewed_extent_breakdown(a, b, c)
