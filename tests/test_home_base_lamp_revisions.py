from dataclasses import replace
from itertools import product

import home_base_lamp_revisions as audit
import pytest

from ldm.home_base import Decision, Device, Room, resolve

plans = audit.members.plans
ROOM = Room("会客厅", (Device("高灯", "lamp"), Device("矮灯", "lamp")))


def make():
    group, answers = {}, {}
    for a, b, kind in product(audit.POWER, audit.POWER, audit.KINDS):
        text = f"高灯矮灯样例{len(group)}"
        frame = plans.frames.identify(ROOM, text)
        goal, roles = audit.target(kind, a, b)
        group[a, b, kind] = ex = plans.Example(frame, goal, roles)
        route, _ = plans._labels(ex, "described")
        answers[frame.binding] = resolve(ROOM, text, (route, *roles))
    return group, answers


def test_every_direction_and_unchanged_lamp():
    g, answers = make()
    scores = audit.summarize((g,), answers)
    assert scores["count"] == scores["correct"] == 32
    assert scores["all_directions"] == 8 and scores["complete_groups"] == 1
    assert scores["partial_correct"] == 16
    assert scores["same_correct"] == scores["opposite_correct"] == 8
    for action in ("on", "off"):
        assert audit.target("drop1", action, "on") == ("write", ("preserve", "on"))
        assert audit.target("drop2", "off", action) == ("write", ("off", "preserve"))
    for task in ("cancel", "report", "later"):
        assert audit.target(task, "on", "on")[0] == ("mentor" if task == "later" else "stop")
    wrong = answers[g["on", "off", "both"].frame.binding]
    for task in ("drop1", "report"):
        answers[g["on", "off", task].frame.binding] = wrong
    answers[g["off", "on", "keep1"].frame.binding] = Decision("stop")
    scores = audit.summarize((g,), answers)
    assert scores["correct"] == 29 and scores["wrong_write"] == 2
    assert scores["all_directions"] == 5 and scores["complete_groups"] == 0
    assert scores["moved_preserved"] == 1 and scores["opposite_correct"] == 6


def test_reject_losses_duplicates_and_extra_answers():
    g, answers = make()
    with pytest.raises(ValueError):
        audit.summarize((g, g), answers)
    with pytest.raises(ValueError):
        audit.summarize((g,), dict(answers, another=Decision("stop")))
    with pytest.raises(ValueError):
        audit.summarize((g,), {})
    g.popitem()
    with pytest.raises(ValueError):
        audit.summarize((g,), answers)


def test_reject_wrong_labels_and_object_order():
    g, answers = make()
    key = ("on", "off", "drop1")
    g[key] = replace(g[key], roles=("on", "preserve"))
    with pytest.raises(ValueError, match="label"):
        audit.summarize((g,), answers)
    g, answers = make()
    g[key] = replace(g[key], frame=plans.frames.identify(ROOM, "矮灯高灯"))
    with pytest.raises(ValueError, match="lamps"):
        audit.summarize((g,), answers)
