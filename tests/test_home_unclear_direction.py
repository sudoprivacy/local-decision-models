import pytest
from home_room_selection import review_unclear_direction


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
