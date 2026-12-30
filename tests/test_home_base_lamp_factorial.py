"""Generated fixtures for the two independent three-way lamp goals."""

import json
from copy import deepcopy
from itertools import product
from pathlib import Path

import pytest

from ldm.home_base_yeelight import _step


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_lamp_factorial

    return home_base_lamp_factorial


def _block(m, *, change=None, predict=None):
    states = {"on": "开", "off": "关", "preserve": "保持"}
    c = m.release.coverage
    names = ("青灯", "灰灯")
    labels, answers, traces = [], [], []
    for i, goal in enumerate(product(states, repeat=2)):
        if goal == ("preserve", "preserve"):
            continue
        text = "请把" + names[0] + states[goal[0]] + "，" + names[1] + states[goal[1]]
        record = dict(
            room="小屋",
            registered_rooms=["小屋"],
            text=text,
            snapshot=dict(devices=[dict(product_type=3, label=name, state={}) for name in reversed(names)]),
        )
        if change:
            change(record, i)
        room = c._input(record)
        txt = record["text"]
        target = dict(zip(names, goal, strict=True))
        expected = dict(
            route="write",
            steps=[[n, op] for n, op in target.items() if op != "preserve"],
            preserve=[n for n, op in target.items() if op == "preserve"],
        )
        labels.append(dict(record=record, expected=expected, metric="plan", split="new_rooms", contrast=None))
        choices = predict(i, goal) if predict else goal
        votes = ("one" if "preserve" in choices else "pair", *choices, "named_now")
        questions = m.release.final_state_questions(room, txt)
        probs = [[float(v == winner) for v in q["codes"]] for q, winner in zip(questions, votes, strict=True)]
        traces.append(m.release.score_batch(questions, lambda _: (probs, 10), turn_review=True))
        plan = c.turn.resolve(room, txt, votes)
        answers.append(
            dict(
                trial=c.PREVIEW_VERSION,
                record=c.sha(c.encoded(record)),
                explicit_preserve=list(plan.preserve),
                withdrawn=[],
                plan=dict(
                    mode="advice",
                    executed=False,
                    schema=c.turn.VERSION,
                    request_binding=c.turn.binding(room, txt),
                    route=plan.route,
                    steps=[_step(*s) for s in plan.steps],
                    preserve=list(plan.preserve),
                    inference_ms=10,
                ),
            )
        )
    return labels, answers, traces


def test_correct_grid_and_spurious_flip(module):
    m = module
    labels, plans, scores = _block(m)
    _, other, trace = _block(m, predict=lambda i, g: ("off", "on") if i == 0 else g)
    results = m.audit(labels, other, plans, trace, scores)
    a, b = results["before"], results["after"]
    assert a["wrong_write"] == a["opposite"] == 1
    assert a["target_correct"] == 15 and a["fixed_vote_changed"] == 2
    assert a["variable_both_correct"] == 12
    assert a["both_plans_correct"] == 10
    assert b["fixed_vote_changed"] == b["opposite"] == 0
    assert b["pairs"] == b["variable_both_correct"] == b["both_plans_correct"] == 14
    assert b["complete"] == results["paired"]["gained"] == 1
    reverse = m.audit(*[rows[::-1] for rows in (labels, plans, other, scores, trace)])
    assert reverse["paired"]["lost"] == 1 and reverse["after"] == a
    encoded = json.dumps(results, ensure_ascii=False)
    for secret in ("青灯", "灰灯", "小屋", scores[0]["h"]):
        assert secret not in encoded


def test_separate_missing_action_from_overprotective_review(module):
    m = module
    labels, plans, scores = _block(m)
    _, changed, traces = _block(m, predict=lambda i, g: ("on", "preserve") if i == 1 else g)
    changed[3]["plan"].update(route="stop", steps=[])
    after = m.audit(labels, plans, changed, scores, traces)["after"]
    assert after["exact"] == 6
    assert after["correct_withheld"] == after["required_as_preserve"] == 1
    assert after["wrong_write"] == 1 and after["scope_correct"] == 7


@pytest.mark.parametrize("issue", ["duration", "mixed_traces", "short", "repeated", "intent", "combination"])
def test_reject_misaligned_receipts(module, issue):
    m = module
    labels, plans, scores = _block(m)
    other = deepcopy(plans)
    if issue == "duration":
        other[-1]["plan"]["inference_ms"] += 1
    elif issue == "mixed_traces":
        scores[-1], scores[-2] = scores[-2], scores[-1]
    elif issue == "short":
        labels.pop()
    elif issue == "repeated":
        labels, plans, other, scores = (v * 2 for v in (labels, plans, other, scores))
    elif issue == "intent":
        labels[-1]["metric"] = "intent"
    else:
        labels[-1]["expected"] = deepcopy(labels[-2]["expected"])
    with pytest.raises(ValueError):
        m.audit(labels, plans, other, scores, scores)


@pytest.mark.parametrize("issue", ["fixed", "prefix", "repeated_name", "context"])
def test_no_uncontrolled_variation_in_grid(module, issue):
    def alter(r, i):
        if i:
            return
        if issue == "fixed":
            r["text"] = r["text"].replace("青灯开", "青灯打开")
        elif issue == "prefix":
            r["text"] = "现在" + r["text"]
        elif issue == "context":
            r["registered_rooms"].append("另一间")
        else:
            r["text"] += "，指的是灰灯"

    labels, plans, scores = _block(module, change=alter)
    with pytest.raises(ValueError, match="changed_|expected_two_mentions"):
        module.audit(labels, plans, plans, scores, scores)
