"""An omitted action must not turn into a new preservation constraint."""

from itertools import product
from pathlib import Path

import pytest

from ldm.home_base import Decision, Device, Room

ROOM = Room("画室", (Device("甲灯", "lamp"), Device("乙灯", "lamp"), Device("纱帘", "curtain")))
TEXT = "先开乙灯再关甲灯，取消第一项"


@pytest.fixture
def experiment(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_withdrawal as candidate

    return candidate


def test_explicit_withdrawal_is_distinct_from_preserving_and_stopping(experiment):
    m = experiment
    assert m.resolve(ROOM, TEXT, ["one", "withdraw", "off", "named_now"]) == Decision(
        "write", (("甲灯", "off"),)
    )
    assert m.resolve(ROOM, TEXT, ["one", "on", "withdraw", "named_now"]) == Decision(
        "write", (("乙灯", "on"),)
    )
    for votes in (
        ["one", "preserve", "off", "named_now"],
        ["pair", "on", "off", "named_now"],
        ["one", "stop", "off", "named_now"],
    ):
        assert m.resolve(ROOM, TEXT, votes) == m.turn.resolve(ROOM, TEXT, votes)
    assert m.resolve(ROOM, TEXT, ["one", "preserve", "off", "named_now"]).preserve == ("乙灯",)


def test_exact_partial_plan_reachable_only_with_a_withdrawal_role(experiment):
    m = experiment
    rows = m.questions(ROOM, TEXT)
    reachable = set()
    additions = set()
    for votes in product(*(q["codes"] for q in rows)):
        plan = m.resolve(ROOM, TEXT, votes)
        if m.WITHDRAW in votes:
            if plan.route != "stop":
                additions.add(plan)
        else:
            assert plan == m.turn.resolve(ROOM, TEXT, votes)
            reachable.add(plan)
    assert additions == {
        Decision("write", ((lamp, action),)) for lamp in ("甲灯", "乙灯") for action in ("on", "off")
    }
    assert additions.isdisjoint(reachable)
    assert Decision("write", (("甲灯", "off"),), ("乙灯",)) in reachable


def test_withdrawal_cannot_override_other_votes(experiment):
    m = experiment
    for votes in (
        ["pair", "withdraw", "on", "named_now"],
        ["one", "withdraw", "on", "hold"],
        ["one", "off", "withdraw", "defer"],
        ["one", "withdraw", "withdraw", "named_now"],
        ["one", "withdraw", None, "named_now"],
        ["one", "withdraw", "preserve", "named_now"],
        ["one", "withdraw", "status", "named_now"],
        ["one", "withdraw", "stop", "named_now"],
        ["stop", "withdraw", "off", "named_now"],
    ):
        assert m.resolve(ROOM, TEXT, votes) == Decision("stop")
    for votes in (["one", "withdraw"], ["one", "withdraw", "other", "named_now"]):
        with pytest.raises(ValueError, match="invalid_withdrawal_choices"):
            m.resolve(ROOM, TEXT, votes)


@pytest.mark.parametrize(
    "text", ["打开甲灯", "开乙灯再关纱帘", "甲灯和乙灯，乙灯别动", "甲灯改为60%，关乙灯", "开灯"]
)
def test_other_requests_retain_the_original_questions(experiment, text):
    m = experiment
    rows = m.questions(ROOM, text)
    assert rows == m.turn.questions(ROOM, text)
    assert all(m.WITHDRAW not in row["codes"] for row in rows)


def test_trial_binding_and_one_batch(experiment):
    m = experiment
    base = m.turn.questions(ROOM, TEXT)
    rows = m.questions(ROOM, TEXT)
    assert rows[::3] == base[::3] and len(rows) == 4
    assert all(x["state"] == y["state"] for x, y in zip(rows, base, strict=True))
    assert m.binding(ROOM, TEXT) != m.turn.binding(ROOM, TEXT)
    calls = []

    def score(batch):
        calls.append(batch)
        return [
            [float(code == winner) for code in row["codes"]]
            for row, winner in zip(rows, ("one", "withdraw", "off", "named_now"), strict=True)
        ], 9

    assert m.infer(ROOM, TEXT, score) == (Decision("write", (("甲灯", "off"),)), 9)
    assert calls == [[(row["state"], row["question"]) for row in rows]]
    assert m.turn.questions(ROOM, TEXT) == base
