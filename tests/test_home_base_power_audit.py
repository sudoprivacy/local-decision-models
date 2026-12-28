"""Joint comparison always re-grades the same bound score rows offline."""

import hashlib
import json
from pathlib import Path

import pytest

from ldm import home_base as h

R = h.Room("样例间", (h.Device("青灯", "lamp"), h.Device("白灯", "lamp")))
T = "开白灯的要求撤回，青灯仍然要亮"
STOP = h.Decision("stop")


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_power_audit

    return home_base_power_audit


def response(audit, codes):
    batch = audit.turn.questions(R, T)
    votes = [[code, [float(k == code) for k in row["codes"]]] for row, code in zip(batch, codes, strict=True)]
    return dict(
        h=hashlib.sha256(json.dumps(batch, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
        ms=1,
        votes=votes,
    )


def scores(audit, pair=("preserve", "on"), peak=0.55):
    j = audit.head.PAIRS.index(pair)
    return [peak if i == j else (1 - peak) / 8 for i in range(9)]


def test_abstention_with_agreed_action(audit):
    rows = response(audit, ["one", "off", "on", "named_now"])
    before, after = audit.compare(R, T, rows, scores(audit))
    assert before == STOP
    assert after == h.Decision("write", (("青灯", "on"),), ("白灯",))
    assert audit.compare(R, T, rows, scores(audit, peak=0.5)) == (STOP, STOP)
    assert audit.compare(R, T, rows, scores(audit, ("on", "on"))) == (STOP, STOP)
    with pytest.raises(ValueError, match="response_mismatch"):
        audit.compare(R, T + "。", rows, scores(audit))
    rows["votes"][0][0] = "pair"
    with pytest.raises(ValueError, match="inconsistent_vote"):
        audit.compare(R, T, rows, scores(audit))


@pytest.mark.parametrize(
    "code",
    [
        ["one", "off", "off", "named_now"],
        ["pair", "preserve", "on", "named_now"],
        ["one", "off", "on", "hold"],
        ["one", "off", "on", "defer"],
        ["stop", "off", "on", "named_now"],
        ["pair", "off", "on", "named_now"],
        ["one", "on", "preserve", "named_now"],
        ["read", "status", "status", "observe"],
        ["mentor", "preserve", "on", "defer"],
        ["one", "preserve", "stop", "named_now"],
    ],
)
def test_existing_decision_or_inconsistent_assignment_remains_unchanged(audit, code):
    rows = response(audit, code)
    before, after = audit.compare(R, T, rows, scores(audit))
    assert before == after == audit.turn.resolve(R, T, code)


@pytest.mark.parametrize("first", ["stop", "status", None])
def test_target_abstention_is_not_permission_to_assume_preservation(audit, first):
    # The same ordered pair can occur alongside a third, unregistered target.
    rows = response(audit, ["one", first, "on", "named_now"])
    if first is None:
        probs = rows["votes"][1][1]
        probs[0] = probs[1] = 0.5
    assert audit.compare(R, T, rows, scores(audit))[1].route == "write"
    assert audit.compare_power_conflict(R, T, rows, scores(audit)) == (STOP, STOP)


def test_power_only_conflict_keeps_the_comparison(audit):
    rows = response(audit, ["one", "off", "on", "named_now"])
    assert audit.compare_power_conflict(R, T, rows, scores(audit)) == (
        STOP,
        h.Decision("write", (("青灯", "on"),), ("白灯",)),
    )
