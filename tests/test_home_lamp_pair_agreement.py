from itertools import product

import pytest
from home_lamp_pair_agreement import combined, power_questions


def test_no_target_when_members_and_scope_differ():
    positions = (2, 0)
    names = ["壁灯", "台灯", "灯带"]
    decisions = [role + "/" + d for role, d in product(("first", "second", "both"), ("on", "off"))]
    decisions.extend([None, "hold", "hold/hold", "mixed"])
    for left, right, scope in product(decisions, decisions, ("first", "second", "both", "hold", None)):
        ballot = combined(names, positions, left, scope, right)
        if left == right and left is not None and scope in ("first", "second", "both") and left.startswith(scope + "/"):
            expected = {"first": {2}, "second": {0}, "both": {0, 2}}[scope]
            assert ballot == ["turn_" + left.split("/")[1] if i in expected else "preserve" for i in range(3)]
        else:
            assert ballot == ["unclear"] * 3


@pytest.mark.parametrize("positions", [(0, 0), (1, -1), (True, 0), (), (0, 2)])
def test_invalid_pair(positions):
    with pytest.raises(ValueError):
        combined(["B", "A"], positions, "first/off", "first", "first/off")


def test_confirmation_keeps_the_utterance_and_names_both_objects():
    raw = " 别动茶几灯，开立灯就行。"
    first, second = power_questions(raw, "立灯", "茶几灯")
    assert first[:2] == second[:2]
    assert first[0]["员工原话"] == raw
    assert first[0]["本次核对的灯具"] == "立灯"
    assert first[0]["另一个提到的灯具"] == "茶几灯"
    assert list(first[2].items()) == list(reversed(second[2].items()))
    for chosen, preserved in [("立灯", "立灯"), ("筒灯", "茶几灯"), ("立灯", "灯带")]:
        with pytest.raises(ValueError):
            power_questions(raw, chosen, preserved)
