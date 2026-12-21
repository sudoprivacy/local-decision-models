import pytest
from home_room_selection import lamp_direction_question, lamp_relation_vote, review_unclear_direction


@pytest.mark.parametrize("raw", ["帮忙点亮落地灯吧", "下周再熄灭玄关灯", "台灯开、吊灯关", "先别开灯"])
def test_direction_explanations_preserve_user_input_and_abstention(raw):
    state, question, choices = lamp_direction_question(raw, named=True)
    assert state == {"员工原话": raw}
    assert list(choices) == ["turn_on", "turn_off", "unclear"]
    assert "点亮" in choices["turn_on"] and "熄灭" in choices["turn_off"]
    assert "各灯不同" in choices["unclear"] and "没有即时开关请求" in choices["unclear"]
    assert lamp_direction_question(raw) == (
        state, question,
        {"turn_on": "现在开灯", "turn_off": "现在关灯", "unclear": choices["unclear"]},
    )


@pytest.mark.parametrize("direction", ["turn_on", "turn_off", "unclear"])
def test_same_input_does_not_carry_named_options_into_a_group_retry(direction):
    raw = "  把窗前的灯点亮。 "
    names = ["壁灯", "吊灯", "顶灯"]
    prompts = []

    def choose(*spec):
        prompts.append(spec)
        return direction, 5

    def batch(questions):
        assert all(q[0]["员工原话"] == raw for q in questions)
        return ["except", ("吊灯",)], 3

    # Even a named proposal must honor the independent direction and scope.
    for kwargs in ({"named": True}, {}):
        assert lamp_relation_vote(raw, names, batch, choose, **kwargs) == ([direction, "preserve", direction], 8)
    assert prompts == [lamp_direction_question(raw, named=True), lamp_direction_question(raw)]


@pytest.mark.parametrize("original", ["turn_on", "turn_off"])
def test_decisive_direction_has_no_extra_vote(original):
    assert review_unclear_direction("原话", original, 11, None) == (original, 11)


@pytest.mark.parametrize(("first", "second", "expected"), [
    ("turn_on", "turn_on", "turn_on"), ("turn_off", "turn_off", "turn_off"),
    ("turn_on", "turn_off", "unclear"), ("turn_off", "turn_on", "unclear"),
    ("unclear", "turn_on", "unclear"), ("turn_off", "unclear", "unclear"),
    ("unclear", "unclear", "unclear"), ("other", "other", "unclear"),
])
def test_direction_needs_matching_polarity_and_only_one_immediate_action(first, second, expected):
    raw = "  一句带原始空格的请求。 "

    def paired(polarity, immediate):
        assert polarity[0] == immediate[0] == {"员工原话": raw}
        assert set(polarity[2]) == set(immediate[2]) == {"turn_on", "turn_off", "unclear"}
        assert list(polarity[2]) == list(reversed(immediate[2]))
        return iter([first, second]), 23

    assert review_unclear_direction(raw, "unclear", 11, paired) == (expected, 34)
