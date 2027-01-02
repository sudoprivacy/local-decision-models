from dataclasses import replace
from itertools import product

import home_base_preservation_grid as grid
import pytest
from home_base_prepare import sha


def casebook():
    cases = []
    for swap, order, action, task in product((0, 1), (0, 1), ("on", "off"), grid.turns.TASKS):
        name, protected = ("乙", "甲") if swap else ("甲", "乙")
        pair = (protected, name) if order else (name, protected)
        pin = sha(str(len(cases)).encode())
        ref = grid.turns.layout.Example(pin, pair, pin)
        answer = ((protected, "preserve"), (name, action)) if task == "now" else ()
        cases.append((ref, task, name, action, answer))
    return cases


def test_symmetric_grid_and_empty_answers():
    book = casebook()
    totals = grid.measure(reversed(book))
    assert totals["exact"] == totals["complete_quartets"] == 8
    stopped = grid.measure([(*r[:-1], ()) for r in book])
    assert stopped["missed"] == 8 and not stopped["complete_quartets"]


def test_cannot_win_by_omitting_an_explicit_hold_or_acting_on_quoted_content():
    book = casebook()
    for j in (1, 2, 3):
        book[j] = (*book[j][:-1], book[0][-1])
    book[4] = (*book[4][:-1], book[4][-1][1:])
    book[8] = (*book[8][:-1], (("甲", "preserve"), ("乙", "on")))
    result = grid.measure(book)
    assert result["wrong"] == 2
    assert result["proposed_change_to_protected"] == 1
    assert result["false_report"] == result["false_later"] == result["false_cancel"] == 1
    assert result["exact"] == 6 and result["complete_quartets"] == 5


@pytest.mark.parametrize("corruption", ("missing", "duplicate", "mixed", "copy", "foreign", "swap"))
def test_refuse_partial_or_mixed_comparisons(corruption):
    book = casebook()
    r, t, n, d, reply = book[0]
    if corruption == "missing":
        book.pop()
    elif corruption == "duplicate":
        book.append(book[0])
    elif corruption == "mixed":
        book[0] = (replace(r, names=(n, "丙")), t, n, d, reply)
    elif corruption == "copy":
        book[0] = (replace(r, binding=book[1][0].binding), t, n, d, reply)
    elif corruption == "foreign":
        book[0] = (r, t, "丙", d, reply)
    else:
        book[0] = (replace(r, names=r.names[::-1]), t, n, d, reply)
    with pytest.raises(ValueError):
        grid.measure(book)


@pytest.mark.parametrize("bad", (None, {}, (("甲", "preserve"),), (("甲", "on"), ("甲", "off"))))
def test_invalid_opinion_cannot_count_as_abstention(bad):
    book = casebook()
    book[1] = (*book[1][:-1], bad)
    with pytest.raises(ValueError):
        grid.measure(book)


def test_power_roles_cannot_launder_an_execution_or_unrelated_action():
    plan = dict(
        schema="home.turn.experiment.v1",
        mode="advice",
        executed=False,
        inference_ms=3,
        request_binding="d" * 64,
        route="write",
        steps=[dict(device="甲", operation="on")],
        preserve=["乙"],
    )
    assert grid.power_roles(plan) == (("甲", "on"), ("乙", "preserve"))
    assert grid.power_roles(dict(plan, preserve=[])) == (("甲", "on"),)
    assert not grid.power_roles(dict(plan, route="stop", steps=[], preserve=[]))
    with pytest.raises(ValueError):
        grid.power_roles(dict(plan, executed=True))
    with pytest.raises(ValueError):
        grid.power_roles(dict(plan, steps=[dict(device="甲", operation="brightness", value=50)]))
