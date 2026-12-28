"""Check the experimental scope vocabulary, never a physical control path."""

from itertools import permutations, product
from pathlib import Path

import pytest

from ldm import home_base as h


@pytest.fixture
def trial(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_lamp_groups

    return home_base_lamp_groups


def room():
    return h.Room(
        "虚拟空间",
        (
            h.Device("甲灯", "lamp"),
            h.Device("乙灯", "lamp"),
            h.Device("丙灯", "lamp"),
            h.Device("纱帘", "curtain"),
            h.Device("面板", "panel", (1,)),
            h.Device("探头", "sensor"),
        ),
    )


@pytest.mark.parametrize("op", ["on", "off", "brightness:37", "kelvin:3800"])
def test_model_selects_exact_remainder_once(trial, op):
    r = room()
    text = (
        "甲灯和丙灯保留，其他灯"
        + {"on": "打开", "off": "关闭", "brightness:37": "调到37%", "kelvin:3800": "设为3800K"}[op]
    )
    votes = ["others/" + op, "preserve", "preserve"]
    rows = trial.questions(r, text)
    assert len(rows) == 3
    assert trial.binding(r, text) != h.digest(r, text)
    called = []

    def score(data):
        called.append(1)
        assert data == [(q["state"], q["question"]) for q in rows]
        assert "乙灯" not in str(data) and "纱帘" not in str(data)
        assert all(state["用户原话"] == text and "gold" not in question for state, question in data)
        return [[int(label == code) for code in q["codes"]] for q, label in zip(rows, votes, strict=True)], 35

    plan, ms = trial.infer(r, text, score)
    assert ms == 35 and called == [1]
    assert plan == h.Decision("write", (("乙灯", op),), ("甲灯", "丙灯"))
    assert [s["questions"][0]["gold"] for s in trial.training_rows(r, text, votes)] == [
        q["codes"].index(v) for q, v in zip(rows, votes, strict=True)
    ]


def test_only_lamps_are_expanded_under_inventory_permutations(trial):
    r = room()
    for order in permutations(r.devices[:3]):
        scope = h.Room(r.name, order + r.devices[3:])
        plan = trial.resolve(scope, "甲灯不变，乙灯和其他灯都开", ["others/on", "preserve", "on"])
        assert set(plan.steps) == {("乙灯", "on"), ("丙灯", "on")}
        assert plan.preserve == ("甲灯",)
        plain = trial.resolve(scope, "甲灯不变，乙灯和其他灯都开", ["one", "preserve", "on"])
        assert plain.steps == (("乙灯", "on"),)


def test_ties_and_disagreement_cannot_expand_scope(trial):
    r = room()
    text = "甲灯和乙灯"
    opts = [None, "on", "off", "status", "stop", "preserve"]
    for left, right in product(opts, repeat=2):
        labels = ["others/off", left, right]
        choice = trial.resolve(r, text, labels)
        if (left, right) in (("preserve", "off"), ("off", "preserve"), ("preserve", "preserve")):
            assert choice.route == "write" and ("丙灯", "off") in choice.steps
            assert set(choice.preserve).isdisjoint(n for n, _ in choice.steps)
        else:
            assert choice == h.Decision("stop")
            with pytest.raises(ValueError):
                trial.training_rows(r, text, labels)
    with pytest.raises(ValueError):
        trial.resolve(r, text, ["others/brightness:37", "preserve", "preserve"])


@pytest.mark.parametrize("text", ["全开", "甲灯乙灯丙灯", "纱帘打开", "甲灯和纱帘", "探头状态", "面板1路"])
def test_outside_domain_preserves_original_questions(trial, text):
    r = room()
    assert trial.questions(r, text) == h.questions(r, text)
    with pytest.raises(ValueError):
        trial.resolve(r, text, ["others/on"] + ["preserve"] * (len(h.questions(r, text)) - 1))


def test_room_change_and_unbound_numbers_fail_closed(trial):
    r = room()
    t = "甲灯别动，其他灯开"
    with pytest.raises(ValueError):
        trial.resolve(h.Room("小房间", (r.devices[0],)), t, ["others/on", "preserve"])
    with pytest.raises(ValueError):
        trial.resolve(r, t, ["others/kelvin:4000", "preserve"])
    with pytest.raises(ValueError):
        trial.infer(r, t, lambda _: ([[1], [0]], 2))
    assert trial.resolve(r, t, [None, "preserve"]) == h.Decision("stop")
