"""Synthetic checks for distinguishing which request was retracted."""

from pathlib import Path

import pytest


@pytest.fixture
def trial(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_pair_edit_review

    return home_base_pair_edit_review


@pytest.mark.parametrize("bad", [(0, 0), (True, 0, 1), (-1, None, 2), (4, 2, 2), (0, 0, 1.0), [1, 2, 3]])
def test_panel_rejects_invalid_votes(trial, bad):
    with pytest.raises(ValueError, match="invalid_edit_panel"):
        trial._vote(bad)


def test_majority_ignores_absent_members(trial):
    assert trial._vote((None, None, 1)) is None
    assert trial._vote((0, 1, 2)) is None
    assert trial._vote((0, 0, None)) == 0


@pytest.mark.parametrize(
    "orders,joint,remaining,expected",
    [
        ((1, None, 1), ("off", "on"), ("on", "on"), ("withdraw", "on")),
        ((2, 2, 1), ("off", None), ("off", "on"), ("off", "withdraw")),
        ((2, 1, 2), ("off", "off"), ("on", "off"), None),
        ((1, 1, 2), ("off", "preserve"), ("off", "preserve"), None),
        ((1, None, 2), ("off", "off"), ("off", "off"), None),
        ((0, 0, 0), ("off", "off"), ("off", "off"), None),
    ],
)
def test_both_heads_must_agree_on_the_remaining_action(trial, orders, joint, remaining, expected):
    out = trial.edits.Alternatives("now", None, None)
    assert trial._select(out, joint, remaining, (2, 2, None), orders) == expected


@pytest.mark.parametrize("kind,order", [(None, 1), (0, 1), (2, None), (3, 1), (2, 3), (0, 0)])
def test_joint_withdrawal_does_not_substitute_for_independent_identity(trial, kind, order):
    pair = ("withdraw", "on")
    out = trial.edits.Alternatives("now", pair, pair)
    assert trial._select(out, pair, ("off", "on"), (kind,) * 3, (order,) * 3) is None


@pytest.mark.parametrize("scope", ["mentor", "stop", "other", None])
def test_nonpower_scope_keeps_priority(trial, scope):
    out = trial.edits.Alternatives(scope, None, None)
    assert trial._select(out, ("on", "on"), ("on", "on"), (2,) * 3, (1,) * 3) == scope


def test_plain_preserve_still_requires_agreement(trial):
    pair = ("on", "preserve")
    spec = trial.edits.Alternatives("now", pair, pair)
    assert trial._select(spec, pair, pair, (1,) * 3, (0,) * 3) == pair
    assert trial._select(spec, pair, pair, (1,) * 3, (3,) * 3) is None
    assert trial._select(spec, pair, pair, (3,) * 3, (0,) * 3) is None
    divergent = trial.edits.Alternatives("now", pair, ("on", "off"))
    assert trial._select(divergent, pair, pair, (1,) * 3, (0,) * 3) is None


def test_no_untrained_stand_ins(trial):
    with pytest.raises(ValueError, match="invalid_pair_edit_model"):
        trial.Reviewer(None, (), ())
    with pytest.raises(ValueError, match="expected_withdrawal_panel"):
        trial.review._check((None,) * 3, trial.review.KIND_VERSION)
