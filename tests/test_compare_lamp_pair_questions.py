import pytest
from compare_lamp_pair_questions import classify, member_questions, role_questions


@pytest.mark.parametrize("power", [True, False])
def test_prompt_has_raw_request_and_only_observed_state(power):
    names = ("茶几灯", "立灯")
    raw = "  他说开茶几灯就好、立灯别动，这是什么意思？  "
    for build, size in ((role_questions, 2), (member_questions, 4)):
        specs = build(raw, names, power)
        assert len(specs) == size
        for first, second in zip(specs[::2], specs[1::2], strict=True):
            assert first[:2] == second[:2]
            assert first[0]["员工原话"] == raw
            assert first[0]["当前开关状态"] == dict.fromkeys(names, "开" if power else "关")
            assert list(first[2].items()) == list(reversed(second[2].items()))
    assert [s[0]["本次核对的灯具"] for s in specs] == [names[0], names[0], names[1], names[1]]


def test_disagreement_is_not_a_vote_to_execute():
    assert classify(["first", "first"]) == "first"
    assert classify(["second", "first"]) is None
    assert classify(["on", "on", "hold", "hold"]) == "first/on"
    assert classify(["hold", "hold", "off", "off"]) == "second/off"
    assert classify(["on", "on", "on", "on"]) == "both/on"
    assert classify(["on", "on", "off", "off"]) == "mixed"
    assert classify(["off", "off", "hold", "off"]) is None
    assert classify(["hold"] * 4) == "hold"
    for invalid in (["hold"], ["on", "on"], ["first"] * 4):
        with pytest.raises(ValueError):
            classify(invalid)


@pytest.mark.parametrize("raw,names,power", [
    ("AA与B", ("A", "B"), True), ("A与B", ("A", "A"), False),
    ("A和AB", ("A", "AB"), False), ("A和B", ("A", "B"), 1),
    ("打开A", ("A", "B"), False),
])
def test_no_inference_of_state_or_missing_names(raw, names, power):
    with pytest.raises(ValueError):
        member_questions(raw, names, power)
