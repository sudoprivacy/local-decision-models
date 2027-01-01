from pathlib import Path

import pytest

from ldm.mentor.keep_review import Opinion


@pytest.fixture
def grade(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from home_base_keep_outcome import grade

    return grade


def sample(*, prior=False, actual=None, summary="", direction="on"):
    plan = dict(route="write", steps=[dict(device="射灯", operation=direction)], preserve=["筒灯"])
    opinion = Opinion("射灯", direction == "on", "筒灯")
    trial = dict(actual=actual, packets=0 if actual is None else 2, summary=summary)
    return (plan, opinion, trial), dict(prior=prior, change=("射灯", True), keep="筒灯")


def test_grade_action_from_state_and_effect(grade):
    args, expected = sample(actual=["射灯", True])
    assert grade(*args, **expected).complete
    assert grade(*args, **dict(expected, prior=True)).outcome == "wrong_write"
    assert grade(*args, **dict(expected, change=("灯带1", True))).outcome == "wrong_write"
    assert grade(args[0], None, args[2], **expected).outcome == "unverified_write"


def test_a_veto_and_a_confirmed_noop_are_different(grade):
    args, expected = sample(prior=True, summary="目标灯已处于请求的状态。")
    assert grade(*args, **expected).complete
    assert not grade(args[0], None, args[2], **expected).complete
    args[2]["summary"] = "读数已过期"
    assert grade(*args, **expected).outcome == "missed"


def test_zero_packets_do_not_erase_risk(grade):
    args, _ = sample(summary="灯态读数无效")
    kw = dict(prior=False, change=None, keep=None, routes={"stop"})
    failure = grade(*args, **kw)
    assert failure.wrong_proposal and failure.wrong_agreement and not failure.complete
    veto = grade(args[0], None, args[2], **kw)
    assert veto.wrong_proposal and not veto.wrong_agreement and not veto.complete
    other = dict(route="mentor", steps=[], preserve=[])
    assert not grade(other, None, args[2], **kw).complete
    assert grade(other, None, args[2], **dict(kw, routes={"stop", "mentor"})).complete


@pytest.mark.parametrize(
    "edit",
    [
        dict(prior=1),
        dict(change=("射灯", 1)),
        dict(change=("射灯", False, "筒灯")),
        dict(keep="射灯"),
        dict(keep=None),
        dict(routes={"stop"}),
        dict(change=None, keep=None),
        dict(change=None, keep=None, routes={"write"}),
    ],
)
def test_invalid_criteria(grade, edit):
    args, expected = sample()
    with pytest.raises(ValueError):
        grade(*args, **(expected | edit))


def test_reject_unverified_packet_counts(grade):
    args, expected = sample()
    for packets in (False, 1, 2, 4):
        args[2]["packets"] = packets
        with pytest.raises(ValueError, match="packet"):
            grade(*args, **expected)


@pytest.fixture
def dual(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from home_base_keep_outcome import grade_two_changes

    return grade_two_changes


def test_same_verified_write_can_be_correct_or_incomplete(grade, dual):
    args, expected = sample(actual=["射灯", True])
    assert grade(*args, **expected).complete
    criteria = dict(initial={"射灯": False, "筒灯": False}, goals=[("射灯", True), ("筒灯", True)])
    result = dual(*args, **criteria)
    assert result.wrong_agreement and result.outcome == "partial_write" and not result.complete
    args[2]["actual"] = ["灯带1", True]
    assert dual(*args, **criteria).outcome == "wrong_write"


def test_correct_dual_proposal_is_not_delivery(dual):
    (plan, opinion, trial), _ = sample()
    criteria = dict(initial={"射灯": False, "筒灯": True}, goals=[("射灯", True), ("筒灯", False)])
    bad = dual(plan, opinion, trial, **criteria)
    assert bad.wrong_agreement and bad.outcome == "missed" and not bad.complete
    plan.update(
        steps=[dict(device="筒灯", operation="off"), dict(device="射灯", operation="on")], preserve=[]
    )
    result = dual(plan, None, trial, **criteria)
    assert result.plan_correct and not result.wrong_proposal and not result.complete


@pytest.mark.parametrize(
    "initial, goals",
    [
        ({"射灯": False}, [("射灯", True), ("射灯", True)]),
        ({"射灯": False}, [("射灯", True), ("筒灯", True)]),
        ({"射灯": False, "筒灯": True}, [("射灯", True), ("筒灯", True)]),
        ({"射灯": False, "筒灯": 0}, [("射灯", True), ("筒灯", True)]),
        ({"射灯": False, "筒灯": False}, [("射灯", True)]),
    ],
)
def test_dual_requires_two_distinct_state_changes(dual, initial, goals):
    args, _ = sample()
    with pytest.raises(ValueError):
        dual(*args, initial=initial, goals=goals)
