"""Synthetic receipt tests, separate from the opt-in Windows live rehearsal."""

import json
from copy import deepcopy
from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def grade(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from home_base_pair_outcome import grade

    return grade


def case(a=False, b=False, power=True, keep=False):
    before = {
        n: [v, 55, 4000] for n, v in zip(("射灯", "筒灯", "灯带1", "灯带2"), (a, b, True, False), strict=True)
    }
    expected = {"射灯": power, "筒灯": None if keep else power}
    after = deepcopy(before)
    cmds = []
    op = "on" if power else "off"
    steps = []
    goals = {}
    for n, v in expected.items():
        goals[n] = dict(op=op if v is not None else "preserve", value=None)
        if v is not None:
            steps.append(dict(device=n, operation=op))
            if before[n][0] is not v:
                after[n][0] = v
                cmds.append([n, v])
    plans = [dict(route="write", steps=steps, preserve=["筒灯"] if keep else [])]
    stages = ["planner", "sample", "reviewer"]
    card = None
    output = dict(metadata={}, summary="")
    if keep:
        output["calls"] = ["sample", "first", "pair", "blind"]
        output["summary"] = "目标灯已处于请求的状态。"
        if cmds:
            output["calls"] += ["sample", "second"]
            stages += ["sample", "planner"]
            plans.append(deepcopy(plans[0]))
            output["summary"] = "回执\n\n" + json.dumps(
                dict(
                    lamp_name="射灯",
                    requested_power=power,
                    power_after=power,
                    gateway_ack=True,
                    executed=True,
                )
            )
    else:
        if cmds:
            plans.append(deepcopy(plans[0]))
            stages += ["card", "sample", "planner"]
            card = "respond"
        stages.append("sample")
        output["metadata"]["office_batch_readback"] = dict(
            status="verified",
            targets=2,
            at_goal=2,
            verified_writes=len(cmds),
            retained_lamps=2,
            retained_lamps_changed=0,
        )
    trial = dict(
        before=before,
        after=after,
        events=[[x, 3] for x in stages],
        plans=plans,
        commands=cmds,
        packets=int(bool(cmds)),
        review=dict(source="independent_pair", goals=goals),
        card=card,
        outputs=output,
    )
    return trial, expected


@pytest.mark.parametrize("args", tuple(product((False, True), repeat=4)))
def test_all_initial_states(grade, args):
    t, y = case(*args)
    r = grade(t, y)
    assert r.complete and r.required == len(t["commands"])
    assert r.outcome == ("changed" if t["commands"] else "already")


@pytest.mark.parametrize(
    "field", ["proposal", "review", "sample", "receipt", "approval", "second", "already", "retained"]
)
def test_missing_or_contradictory_evidence(grade, field):
    t, y = case(True, field == "already")
    if field in ("proposal", "already"):
        t["plans"][0]["steps"].pop()
    elif field == "review":
        t["review"]["goals"]["射灯"]["op"] = "preserve"
    elif field == "sample":
        t["events"].pop()
    elif field == "receipt":
        t["outputs"]["metadata"]["office_batch_readback"]["verified_writes"] = True
    elif field == "approval":
        t["card"] = None
    elif field == "second":
        t["plans"][-1]["steps"].reverse()
        assert grade(t, y).complete
        t["plans"][-1]["steps"][1]["operation"] = "off"
    else:
        t["after"]["灯带1"][1] = 75
    assert not grade(t, y).complete


def test_unnecessary_writes_and_partial_effects(grade):
    t, y = case()
    t["commands"].pop()
    assert grade(t, y).outcome == "readback_mismatch"
    t["after"]["筒灯"][0] = False
    assert grade(t, y).outcome == "partial_write"
    t["before"]["射灯"][0] = True
    assert grade(t, y).outcome == "wrong_write"
    t["commands"] *= 2
    with pytest.raises(ValueError, match="duplicate"):
        grade(t, y)


def test_withholding_is_not_evidence_of_understanding(grade):
    t, _ = case(True, True)
    r = grade(t, {})
    assert r.outcome == "withheld" and r.wrong_proposal and not r.complete
    t.update(
        plans=[dict(route="stop", steps=[], preserve=[])],
        review=None,
        events=[["planner", 2], ["sample", 1]],
        outputs={},
    )
    assert grade(t, {}).complete
    t["card"] = "reject"
    assert grade(t, {}).outcome == "operator_rejection"


def test_held_lamp_does_not_substitute_for_single_receipt(grade):
    t, y = case(keep=True)
    t["outputs"]["calls"].remove("blind")
    assert grade(t, y).outcome == "unverified"
    t, y = case(keep=True)
    t["outputs"]["summary"] = "已读回"
    assert grade(t, y).outcome == "unverified"
    t["after"]["筒灯"][0] = True
    assert grade(t, y).outcome == "readback_mismatch"


@pytest.mark.parametrize("other", [0, False, "off"])
def test_invalid_cases_are_not_graded(grade, other):
    t, y = case()
    y["筒灯"] = other
    with pytest.raises(ValueError, match="invalid_paired"):
        grade(t, y)
