import pytest
from compare_scene_batch import EXPECTED, agreement, scene_batch, unrelated_cases
from compare_scene_identity import TITLES
from home_room_request_purpose import purpose_question


def test_scene_questions_share_original_turn_and_catalog_entry():
    text = " 同事说，先不要打开晚餐场景。 "
    purpose = purpose_question(text)
    batch = scene_batch(text, "晚餐", purpose)
    assert len(batch) == len(EXPECTED)
    assert batch[0][1:] == purpose[1:]
    assert purpose[0] == {"员工原话": text}
    for (frame, question, options), expected in zip(batch, EXPECTED, strict=True):
        assert text in frame.values() and "晚餐" in frame.values()
        assert question and expected in options and len(options) >= 2


def test_rejects_a_different_input_and_empty_names():
    with pytest.raises(ValueError):
        scene_batch("执行餐后", "餐后", purpose_question("取消餐后"))
    with pytest.raises(ValueError):
        scene_batch("执行餐后", "  ", purpose_question("执行餐后"))


@pytest.mark.parametrize("index", range(len(EXPECTED)))
def test_agreement_does_not_recover_after_a_negative_vote(index):
    answers = list(EXPECTED)
    assert agreement(answers) == [True] * 5
    answers[index] = "negative"
    assert agreement(answers) == [index >= n for n in range(3, 8)]


@pytest.mark.parametrize("votes", [(), EXPECTED[:-1], (*EXPECTED, "other")])
def test_partial_or_surplus_batch(votes):
    assert agreement(votes) == [False] * 5


def test_unrelated_inputs_repeated_for_each_catalog():
    cases = list(unrelated_cases(TITLES))
    assert len(cases) == 60 and len({c[3] for c in cases}) == 20
    for i, (group, k, title, raw, tag) in enumerate(cases):
        assert (group, k, tag) == ("device", i, "unrelated")
        assert title == TITLES[i // 20] and title not in raw
