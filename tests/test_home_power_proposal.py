import json
from collections import Counter

from home_power_proposal import PROPOSALS, check_power_proposal, proposal_question
from home_undo_proposal_training import build, frozen_examples


def test_veto_only_changes_deliberately_requested_power_proposals():
    initial = {"target": "L3", "target_power": False, "action": "review_restore", "inference_ms": 73}
    raw = "可以告诉我怎么撤回那次开灯吗？"
    def vote(expected):
        def choose(state, question, options):
            assert state == {"员工原话": raw, "待核对的处理方式": PROPOSALS["review_restore"]}
            assert expected is None or expected in options
            return expected, 8
        return choose

    assert check_power_proposal(initial, raw, vote("match")) == {**initial, "inference_ms": 81}
    for label, action in (("different", "clarify"), (None, "clarify"), ("wait", "clarify"), ("answer", "question")):
        assert check_power_proposal(initial, raw, vote(label)) == {
            "target": None, "action": action, "inference_ms": 81}
    clarify = {"target": None, "action": "unavailable", "inference_ms": 20}
    assert check_power_proposal(clarify, raw, None) is clarify


def test_proposal_contrasts_preserve_input_and_split():
    rehearsal = [{"state": json.dumps({"员工原话": f"synthetic-{i}"})} for i in range(128)]
    held = {text for text, _ in frozen_examples()}
    rows, _ = build(rehearsal, held)
    assert rows == build(rehearsal, held)[0]
    labels = Counter()
    for row in rows:
        state = json.loads(row["state"])
        assert state["员工原话"] not in held
        if "待核对的处理方式" not in state:
            continue
        q = row["questions"][0]
        labels[q["options"][q["gold"]]] += 1
    assert sorted(labels.values()) == [96, 96, 128, 256]
