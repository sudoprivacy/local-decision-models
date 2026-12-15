import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from compare_lamp_pair_layouts import PAIRS, best_room_plan, challenge, partition_plans, score_layout
from lamp_pair_power import CHOICES
from score_lamp_power_facts import assemble, questions


def certain(choice):
    return {k: float(k == choice) for k in CHOICES}


@pytest.mark.parametrize("plan", ["+-..", "-+..", "++++", "--.+", "..-+", "-+-+"])
def test_complete_graph_recovers_every_settings_pair(plan):
    tables = [certain(plan[a] + plan[b]) for a, b in PAIRS]
    assert best_room_plan(tables) == plan
    assert partition_plans(tables) == [plan] * 3


def test_pair_table_errors_and_genuine_no_action():
    assert best_room_plan([certain("outside") for _ in PAIRS]) is None
    assert best_room_plan([certain("..") for _ in PAIRS]) is None
    assert best_room_plan([{k: 0.1 for k in CHOICES} for _ in PAIRS]) is None
    with pytest.raises(ValueError):
        best_room_plan([certain("..")])
    with pytest.raises(ValueError):
        best_room_plan([{k: 0.11 for k in CHOICES} for _ in PAIRS])


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_answer_scores_follow_device_names_when_either_order_changes(monkeypatch, flip, reverse):
    import home_target_score

    names = ["灯甲", "灯乙", "灯丙", "灯丁"]
    states = dict(zip(names, ["开", "关", "保持", "开"], strict=True))
    case = {"text": "给灯甲和灯丁开灯，把灯乙关掉。", "names": names}

    def option_rows(engine, rows):
        answers = []
        for state, prompt in rows:
            assert state["原话"] == case["text"]
            first, second = state["本题两盏"]
            answer = f"{first}：{states[first]}；{second}：{states[second]}"
            assert prompt["options"].count(answer) == 1
            answers.append([float(opt == answer) for opt in prompt["options"]])
        return answers, 1

    monkeypatch.setattr(home_target_score, "score_option_rows", option_rows)
    monkeypatch.setattr(home_target_score, "option_probabilities", lambda reply: reply)
    result = score_layout(None, case, flip, reverse)
    assert partition_plans(result["scores"]) == ["+-.+"] * 3
    assert best_room_plan(result["scores"]) == "+-.+"


def test_binary_plan_requires_a_whole_request_and_consistent_answers():
    raw = "请打开壁灯，射灯关掉"
    names = ["壁灯", "顶灯", "床头灯", "射灯"]
    rows = list(questions(raw, names))
    assert len(rows) == 9
    assert all(state["员工原话"] == raw and state["房间内的灯"] == names for state, _ in rows)
    assert [state["现在核对的灯"] for state, _ in rows[1:]] == [name for name in names for _ in range(2)]
    bits = [True, True, False, False, False, False, False, False, True]
    assert assemble(bits) == "+..-"
    assert assemble([False] + bits[1:]) is None
    assert assemble([False] + bits[1:], require_execution=False) == "+..-"
    assert assemble([True, True, True] + bits[3:]) is None
    assert assemble([None] + bits[1:]) is None


def test_swapped_requests_retain_exact_recipient_labels_under_room_reordering():
    rows = challenge()
    for offset in (0, 16):
        for i, j in ((0, 1), (2, 3)):
            left, right = rows[offset + i], rows[offset + j]
            assert left["names"] == right["names"]
            assert left["want"] == right["want"].translate(str.maketrans("+-", "-+"))
    assert len({(r["text"], tuple(r["names"])) for r in rows}) == 32
