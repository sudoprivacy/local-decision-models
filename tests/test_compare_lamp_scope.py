from copy import deepcopy
import json

import pytest

from compare_lamp_scope import compare, held_out, scope_questions
from home_room_selection import group_scope_question

ROSTER = ["层架灯2", "阅读灯", "层架灯1", "墙灯"]


def test_comparisons_keep_the_complete_utterance_and_inventory():
    raw = "  帮我开阅读灯，墙灯保持原状。  "
    questions = scope_questions(raw, ROSTER)
    assert questions["baseline"] == group_scope_question(raw, False)
    for name in ("count", "task"):
        state, _, choices = questions[name]
        assert state == {"员工原话": raw, "登记照明": ROSTER}
        assert "group" in choices
    for invalid in ([], ["看台灯"], ["同名", "同名"]):
        with pytest.raises(ValueError):
            scope_questions(raw, invalid)


def test_paired_review_observes_reversed_order_without_dispatch():
    raw = "帮我开这两盏灯"
    asked = []

    class Scorer:
        def choose(self, state, question, labels, **kw):
            assert raw in state.values() and kw == {"require_full_input": True}
            asked.append(deepcopy(labels))
            return labels[-1], 12

        def partition_infer(self, views):
            for view, names in zip(views, [ROSTER, ROSTER[::-1]], strict=True):
                assert json.loads(view["messages"][0]["content"]) == {
                    "员工原话": raw, "可直接开关的房间灯具": names}
            return [[{"probs": [0, 0, 1, 0]}, {"probs": [1, 0, 0]}]] * 2

    result = compare(Scorer(), raw, ROSTER)
    assert len(asked) == 3
    assert result["baseline"]["choice"] is False
    assert result["joint"]["stable"] is None


def test_holdouts_distinguish_both_one_and_no_uniform_action():
    rows = list(held_out(ROSTER))
    assert len(rows) == len(set(text for _, text, _ in rows)) == 128
    assert sum(plan is None for _, _, plan in rows) == 64
    assert sum(kind == "one" for kind, _, _ in rows) == 32
    for kind, _, plan in rows:
        if plan is not None:
            assert len(plan) == 4 and len(set(plan) - {"."}) == 1
            assert (len(plan.strip(".")) > 0)
            assert (len(plan.replace(".", "")) == 1) is (kind == "one")
    assert rows[0][2] == "++.." and rows[2][2] == ".+++" and rows[4][2] == "+..."
    with pytest.raises(ValueError):
        list(held_out(ROSTER[:-1]))
