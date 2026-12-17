import json
from collections import Counter

import pytest
from home_scene_nomination import cases, review, training_rows


def test_training_receipt_and_label_distribution():
    train = list(cases(held=False))
    holdout = list(cases(held=True))
    assert len(train) == 384 and len(holdout) == 192
    assert len({(raw, name) for _, raw, name in train + holdout}) == 576
    assert len({raw for _, raw, _ in train}) == 368
    assert len({raw for _, raw, _ in holdout}) == 184
    assert not {raw for _, raw, _ in train} & {raw for _, raw, _ in holdout}
    train_titles = {t for _, _, t in train}
    holdout_titles = {t for _, _, t in holdout}
    assert all(name not in raw for _, raw, _ in train for name in holdout_titles)
    assert all(name not in raw for _, raw, _ in holdout for name in train_titles)
    assert Counter(category for category, *_ in train) == {
        "now": 160, "version": 64, "reported": 32, "hold": 32, "later": 32, "change": 32, "help": 32,
    }


def test_identical_requests_with_distinct_complete_names():
    for held, expected in [(True, 8), (False, 16)]:
        pairs = {}
        for kind, raw, title in cases(held=held):
            pairs.setdefault(raw, []).append((title, kind))
        contrasts = [sorted(rows) for rows in pairs.values() if len(rows) > 1]
        assert len(contrasts) == expected
        for (short, short_kind), (full, full_kind) in contrasts:
            assert full.startswith(short) and short_kind == "version" and full_kind == "now"


def test_training_rows_match_inference_in_both_orders():
    labels = {(raw, title): kind == "now" for kind, raw, title in cases(held=False)}
    rows = training_rows()
    assert rows == training_rows()
    sides = set()
    for entry in rows:
        data = json.loads(entry["state"])
        raw, title = data["员工原话"], data["完整登记名"]
        truth = labels.pop((raw, title))
        task, = entry["questions"]
        reverse = task["options"] != list(review(raw, title)[2].values())
        sides.add((reverse, truth))
        state, question, options = review(raw, title, reverse=reverse)
        assert state == data and task["question"] == question
        assert state["名称前原文"] + title + state["名称后原文"] == raw
        assert list(options.values()) == task["options"]
        assert list(options)[task["gold"]] == truth
    assert not labels and len(sides) == 4


@pytest.mark.parametrize("utterance, title", [
    ("开启休息", "午休"), ("午休和午休", "午休"), ("午休", ""), ("", None), (False, "午休"),
])
def test_ambiguous_or_absent_name_cannot_be_scored(utterance, title):
    with pytest.raises(ValueError):
        review(utterance, title)
