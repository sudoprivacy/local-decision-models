import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from evaluate_lamp_member_setting import outcomes
from home_lamp_member_setting import KEEP, OUTSIDE, assemble_member_plan, member_questions
from prepare_lamp_member_setting import KINDS, example


def test_member_prompt_preserves_full_utterance_without_a_target_answer():
    for kind in KINDS:
        case, answers = example(random.Random(931), kind, held=True)
        specs = member_questions(case["text"], case["room"])
        assert set(answers) == {label for label, *_ in specs}
        assert all(state["员工原话"] == case["text"] and answers[label] in menu
                   for label, state, _, menu in specs)
        # The inventory identifies each question's subject; it supplies no target values.
        assert all(set(state) == {"员工原话", "已登记的灯", "正在核对的灯"} for _, state, _, _ in specs)
        assert assemble_member_plan(answers) == case["expected"]


def test_recipients_are_independent_of_inventory_order_and_extra_or_missing_members_are_errors():
    votes = {"left": 23, "other": KEEP, "right": "off", "center": KEEP}
    expected = {"left": {"brightness_percent": 23}, "right": {"power": False}}
    assert assemble_member_plan(dict(reversed(votes.items()))) == expected
    for undecided in (None, OUTSIDE):
        assert assemble_member_plan({**votes, "center": undecided}) is None
    wrong = {"left": {"brightness_percent": 22}, "center": {"power": False}}
    assert set(outcomes(wrong, expected, partial_labels=False)) == {
        "wrong", "extra_lamp", "missing_lamp", "wrong_setting"}
    assert outcomes(wrong, None, partial_labels=True) == ["multiple_on_control"]


def test_duplicate_alias_or_offline_member_cannot_create_an_addressable_slot():
    case, _ = example(random.Random(4), "pair", held=True)
    room = case["room"]
    devices = room["devices"]
    devices[1]["display_name"] = devices[0]["display_name"]
    assert not member_questions(case["text"], room)
    devices[0]["online"] = False
    assert devices[0]["label"] not in {label for label, *_ in member_questions(case["text"], room)}
