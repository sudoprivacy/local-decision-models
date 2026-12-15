import sys
import json
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from compare_complete_lamp_plans import proposals, rescore, verification_question
from compare_lamp_pair_layouts import PAIRS
from lamp_pair_power import CHOICES
from lamp_plan_verifier_training import training_rows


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


def test_training_pairs_keep_raw_request_and_vary_whether_the_right_plan_is_available():
    rows = training_rows()
    assert len(rows) == 320 and rows == training_rows()
    seen = {}
    rejected = 0
    for row in rows:
        state = json.loads(row["state"])
        assert set(state) == {"员工原话", "本房间灯具"}
        q, = row["questions"]
        choices = q["options"]
        assert len(set(choices)) == 5
        abstain, = [s for s in choices if s.startswith("不提交任何方案")]
        chosen = choices[q["gold"]]
        rejected += chosen == abstain
        seen.setdefault(row["state"], []).append((chosen, choices))
    assert rejected == 160
    # A positive example is paired with the same utterance and room but no matching option.
    count = 0
    for pairs in seen.values():
        for chosen, _ in pairs:
            if not chosen.startswith("不提交任何方案") and any(
                a.startswith("不提交任何方案") and chosen not in available for a, available in pairs
            ):
                count += 1
    assert count >= 80
