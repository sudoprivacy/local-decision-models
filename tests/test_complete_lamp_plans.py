import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from compare_complete_lamp_plans import proposals, rescore, verification_question
from compare_lamp_pair_layouts import PAIRS
from lamp_pair_power import CHOICES


def test_shortlist_keeps_complete_plan_and_drops_arbitrary_cutoff_ties():
    goal = "+-.."
    rows = [{k: float(k == goal[a] + goal[b]) for k in CHOICES} for a, b in PAIRS]
    assert proposals(rows) == [goal]
    assert proposals([{k: 0.1 for k in CHOICES} for _ in PAIRS]) == []


@pytest.mark.parametrize("choice", ["-..+", None])
def test_reversed_answers_refer_to_the_same_four_lamps(monkeypatch, choice):
    import home_target_score

    case = {"text": "请关甲开丁，其余保持。", "names": list("甲乙丙丁")}
    plans = ["-..+", ".+..", None]
    expected, prompt = verification_question(case["text"], case["names"], plans)
    answer = prompt["options"][plans.index(choice)]

    def score(_engine, inputs):
        assert len(inputs) == 2
        assert inputs[0][1]["options"] == inputs[1][1]["options"][::-1]
        assert all(state == expected for state, _ in inputs)
        return [[float(item == answer) for item in q["options"]] for _, q in inputs], 1

    monkeypatch.setattr(home_target_score, "score_option_rows", score)
    monkeypatch.setattr(home_target_score, "option_probabilities", lambda x: x)
    assert rescore(None, case, plans[:-1]) == (choice, choice, 1)
