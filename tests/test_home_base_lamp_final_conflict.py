"""Synthetic disagreement cases. The extra review can only suppress suggested writes."""

from copy import deepcopy
from pathlib import Path

import pytest
from test_home_base_lamp_intent import _head
from test_home_base_release_audit import trio


@pytest.fixture
def trial(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_lamp_final_conflict as m

    return m


def _panel(m, a=0, b=0):
    return _head(m.intent, 3, a), _head(m.intent, 5, b)


def _scores(m, record, codes, support):
    release = m.intent.audit
    room = release.coverage._input(record)
    rows = release.final_state_questions(room, record["text"])
    probs = []
    for row, code, p in zip(rows, codes, support, strict=True):
        k = row["codes"].index(code)
        values = [0.0] * len(row["codes"])
        values[k], values[k - 1] = p, 1 - p
        probs.append(values)
    return release.score_batch(rows, lambda _: (probs, 10), turn_review=True)


def test_dispute_with_hold_never_supplies_the_missing_action(trial):
    labels, _, plans = trio(trial.intent.audit)
    r, old = labels[0]["record"], plans[0]
    original = deepcopy(old)
    strict = trial.build(_panel(trial))
    denied = strict(r, old)
    assert denied.votes == (0, 0)
    assert denied.receipt["plan"]["abstained"] == "lamp_hold_conflict"
    assert denied.receipt["plan"]["route"] == "stop"
    assert denied.receipt["plan"]["steps"] == denied.receipt["plan"]["preserve"] == []
    assert denied.receipt["withdrawn"] == denied.receipt["explicit_preserve"] == []
    assert strict(r, denied.receipt).receipt == denied.receipt
    assert original == old


@pytest.mark.parametrize("a,b", [(0, 1), (0, None), (8, 8), (2, 2)])
def test_no_clear_independent_disagreement(trial, a, b):
    labels, _, plans = trio(trial.intent.audit)
    r, old = labels[0]["record"], plans[0]
    assert trial.build(_panel(trial, a, b))(r, old).receipt == old


def test_withdrawn_not_relabelled_as_missing(trial):
    labels, _, plans = trio(trial.intent.audit)
    r, old = labels[0]["record"], plans[0]
    old["withdrawn"], old["explicit_preserve"] = old["explicit_preserve"], []
    out = trial.build(_panel(trial))(r, old)
    assert not out.votes and out.receipt == old


@pytest.mark.parametrize("first,second,stop", [(0.98, 0.6, True), (0.98, 0.90, True), (0.67, 0.98, False)])
@pytest.mark.parametrize("index", [0, 2])
def test_confidence_of_undisputed_target_is_irrelevant(trial, first, second, stop, index):
    labels, _, plans = trio(trial.intent.audit)
    r, old = labels[index]["record"], plans[index]
    choices = ("one", "on", "preserve", "named_now") if not index else ("pair", "on", "off", "named_now")
    raw = _scores(trial, r, choices, (1.0, first, second, 1.0))
    original = deepcopy((old, raw))
    check = trial.disputed_targets(_panel(trial))
    out = check(r, old, raw)
    assert out == check(r, old, raw)
    assert (old, raw) == original and not out.receipt["plan"]["executed"]
    if stop:
        assert out.receipt["plan"]["route"] == "stop"
        assert not out.receipt["plan"]["steps"]
    else:
        assert out.receipt == old


@pytest.mark.parametrize("issue", ["duration", "winner", "room", "record", "execution"])
def test_disputed_field_requires_matched_evidence(trial, issue):
    labels, _, plans = trio(trial.intent.audit)
    r, old = labels[0]["record"], plans[0]
    raw = _scores(trial, r, ("one", "on", "preserve", "named_now"), (1.0, 1.0, 0.6, 1.0))
    if issue == "duration":
        raw["ms"] += 10
    elif issue == "winner":
        raw["votes"][2][0] = "off"
    elif issue == "room":
        raw["h"] = "0" * 64
    elif issue == "record":
        old["record"] = "0" * 64
    else:
        old["plan"]["executed"] = True
    with pytest.raises(ValueError):
        trial.disputed_targets(_panel(trial))(r, old, raw)


def test_duplicate_reviewers_are_rejected(trial):
    a, _ = _panel(trial)
    with pytest.raises(ValueError, match="duplicate"):
        trial.disputed_targets((a, deepcopy(a)))
