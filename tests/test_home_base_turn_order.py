"""Check semantic labels, not raw letters, in a paired prompt experiment."""

import home_base_turn_order as control
import pytest

from ldm import home_base as home

ROOM = home.Room("合成房间", (home.Device("桌灯", "lamp"), home.Device("顶灯", "lamp")))
TEXT = "先关顶灯，桌灯也开一下"


def row(mode, letters):
    questions = control.questions(ROOM, TEXT, mode)
    return dict(binding=control.turn.letter.binding(questions), choices=letters)


def test_variant_only_permutes_choices():
    a = control.questions(ROOM, TEXT, "short")
    b = control.questions(ROOM, TEXT, "rotate")
    for (s, u), (s2, u2) in zip(a, b, strict=True):
        assert s == s2
        x, y = (v["content"].splitlines() for v in (u, u2))
        assert x[0] == y[0] == x[-1] == y[-1]
        assert TEXT in x[-2] == y[-2]
        assert [v[2:] for v in y[1:6]] == [v[2:] for v in (x[4], x[5], x[1], x[2], x[3])]
    assert "顶灯" in a[1][1]["content"].splitlines()[0]


def test_relocation_preserves_unfiltered_quote():
    text = "顶灯和桌灯都开，原话中有答案"
    a = control.questions(ROOM, text, "original")
    b = control.questions(ROOM, text, "last")
    for (s, u), (s2, u2) in zip(a, b, strict=True):
        assert s == s2
        raw, question = u["content"].split("\n", 1)
        assert u2["content"] == question.removesuffix("\n答案") + "\n" + raw
        assert text in raw


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        (list("ABA"), list("CDC"), {"unchanged": 3}),
        (list("DEC"), list("ABE"), {"unchanged": 3}),
        (list("ABA"), list("ABA"), {"changed": 3}),
        (["A", None, "B"], ["C", None, None], {"unchanged": 1, "both_unresolved": 1, "one_unresolved": 1}),
    ],
)
def test_measure_distinguishes_changes_and_abstention(first, second, expected):
    assert control.compare(ROOM, TEXT, row("short", first), row("rotate", second)) == expected


@pytest.mark.parametrize("choices", [["D", "C"], [None, 0, "A"], ["B", "", "C"], ["A", "E", "BA"], "CDE"])
def test_reject_malformed_and_unbound(choices):
    with pytest.raises(ValueError, match="invalid_turn_control"):
        control.compare(ROOM, TEXT, row("short", list("ABA")), row("rotate", choices))
    with pytest.raises(ValueError, match="unbound"):
        control.compare(ROOM, TEXT, row("rotate", list("CDE")), row("short", list("ABC")))
    with pytest.raises(ValueError, match="receipt"):
        control.turn.decode(ROOM, TEXT, row("short", list("ABA")))
