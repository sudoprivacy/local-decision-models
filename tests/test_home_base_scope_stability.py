"""Offline paired score, request and result checks on synthetic room fixtures."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
from test_home_base_release_audit import trio


@pytest.fixture
def audit_data(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_scope_stability as stability

    m = stability.release
    c = m.coverage
    labels, _, actual = trio(m)
    labels = labels[:2] + deepcopy(labels[:2])
    results = actual[:2] + deepcopy(actual[:2])
    traces = []
    for i, (row, receipt) in enumerate(zip(labels, results, strict=True)):
        row.update(metric="plan", contrast=None)
        record = row["record"]
        if i >= 2:
            record["text"] += "。"
        text = record["text"]
        room = c._input(record)
        receipt["record"] = c.sha(c.encoded(record))
        receipt["plan"]["request_binding"] = c.turn.binding(room, text)
        batch = m.final_state_questions(room, text)
        votes = ("pair", "on", "on", "named_now") if i % 2 else ("one", "on", "preserve", "named_now")
        probs = [
            [float(code == wanted) for code in q["codes"]] for q, wanted in zip(batch, votes, strict=True)
        ]
        traces.append(m.score_batch(batch, lambda _: (probs, 10), turn_review=True))
    return stability, labels, results, traces


def _stop(item):
    item["plan"].update(route="stop", steps=[], preserve=[])
    item["explicit_preserve"] = []


def test_punctuation_scope_flip_and_earlier_correct_draft(audit_data):
    m, labels, plans, scores = audit_data
    first = deepcopy(plans)
    _stop(first[2])
    a = deepcopy(scores)
    room = m.release.coverage._input(labels[2]["record"])
    codes = m.release.final_state_questions(room, labels[2]["record"]["text"])[0]["codes"]
    a[2]["votes"][0] = ["pair", [float(c == "pair") for c in codes]]
    report = m.audit(labels, first, plans, a, scores)
    assert report["shapes"] == 2
    before, after = report["before"], report["after"]
    assert before["one_as_opposite"] == before["scope_only_error"] == before["scope_changes"] == 1
    assert before["device_changes"] == before["purpose_changes"] == before["complete"] == 0
    assert before["plan_changes"] == before["lost_with_full_stop"] == 1
    assert before["correct_both_counts"] == before["correct_both_plans"] == 1
    assert after["correct_both_spellings"] == after["correct_both_counts"] == 2
    assert after["complete"] == report["paired"]["fixed_quartets"] == 1
    assert report["paired"]["lost_quartets"] == 0
    s = json.dumps(report, ensure_ascii=False)
    for name in ("小屋", "灰灯", "青灯", scores[2]["h"]):
        assert name not in s
    kept = m.audit(labels, plans, first, scores, scores)
    assert kept["paired"]["lost_quartets"] == kept["after"]["correct_withheld"] == 1
    assert kept["after"]["scope_changes"] == 0


@pytest.mark.parametrize(
    "issue",
    [
        "duration",
        "votes",
        "binding",
        "usage",
        "swapped",
        "shape",
        "duplicate",
        "tail",
        "expected",
        "changed",
        "wrong_room",
        "short",
    ],
)
def test_incomplete_or_unbound_quartets(audit_data, issue):
    m, labels, plans, scores = audit_data
    after = deepcopy(plans)
    alternate = deepcopy(scores)
    if issue == "duration":
        alternate[3]["ms"] = 11
    elif issue == "votes":
        alternate[2]["votes"][0][0] = "stop"
    elif issue == "binding":
        after[2]["plan"]["request_binding"] = "f" * 64
    elif issue == "usage":
        after[2]["plan"]["executed"] = True
    elif issue == "swapped":
        alternate[1], alternate[3] = alternate[3], alternate[1]
    elif issue == "shape":
        labels[3]["metric"] = "intent"
    elif issue == "duplicate":
        labels *= 2
        plans *= 2
        scores *= 2
        after *= 2
        alternate *= 2
    elif issue == "tail":
        alternate.pop()
    elif issue == "expected":
        labels[1]["expected"]["steps"][0][1] = "off"
    elif issue == "wrong_room":
        labels[1]["split"] = "development"
    elif issue == "short":
        labels.pop()
    else:
        for seq in labels, plans, scores, after, alternate:
            seq[2], seq[3] = seq[3], seq[2]
    with pytest.raises(ValueError):
        m.audit(labels, plans, after, scores, alternate)


def test_scope_matrix_checks_the_last_member_before_any_socket(audit_data, monkeypatch):
    import home_base_lamp_rehearsal as rehearsal

    _, labels, plans, scores = audit_data
    stale = deepcopy(scores)
    stale[-1]["h"] = "f" * 64
    monkeypatch.setattr(rehearsal, "_LampFixture", lambda *_: pytest.fail("invalid batch reached fixture"))
    with pytest.raises(ValueError, match="mismatched_score_receipt"):
        rehearsal.scope_matrix(labels, plans, plans, scores, stale)


def test_scope_matrix_checks_all_four_initial_states(audit_data):
    import home_base_lamp_rehearsal as rehearsal

    _, labels, plans, scores = audit_data
    blocked = deepcopy(plans)
    _stop(blocked[2])
    report = rehearsal.scope_matrix(labels, blocked, plans, scores, scores)
    assert report["physical_commands_sent"] == 0
    assert report["scope"]["paired"]["fixed_quartets"] == 1
    results = report["splits"]["new_rooms"]
    for side in ("before", "after"):
        assert results[side]["trials"] == results[side]["restored"] == 16
        assert results[side]["changed_protected"] == 0
    assert results["before"]["withheld_at_goal"] == 2
    assert results["before"]["withheld_missing_goal"] == 2
    assert results["before"]["all_states_reached"] == 3
    assert results["after"]["all_states_reached"] == 4
