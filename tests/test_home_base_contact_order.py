"""Prompt-only contact ablation, with synthetic scores and no devices."""

from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def pair(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_contact_order as arm

    h = arm.h
    room = h.Room(
        "样板间",
        (
            h.Device("面板1", "panel", (1, 2)),
            h.Device("继电器2", "relay", (1, 2)),
            h.Device("面板10", "panel", (1, 2)),
            h.Device("落地灯", "lamp"),
        ),
    )
    return arm, room, "闭合继电器2第1路，断开面板10第2路，最后只要第二件"


def _trace(arm, batch, labels):
    def score(rows):
        assert rows == [(row["state"], row["question"]) for row in batch]
        return [
            [int(option == label) for option in row["codes"]]
            for row, label in zip(batch, labels, strict=True)
        ], 7

    return arm.score_batch(batch, score, turn_review=True)


def test_modify_only_two_questions_in_mention_order(pair):
    arm, room, text = pair
    original = arm.turn.questions(room, text)
    new = arm.questions(room, text)
    assert arm.turn.binding(room, text) != arm.binding(room, text)
    assert new[0] == original[0] and new[-1] == original[-1]
    assert all(row["state"]["用户原话"] == text for row in new)
    for idx, name, position in ((1, "继电器2", "第一"), (2, "面板10", "第二")):
        assert new[idx]["state"]["指定对象"] == name
        assert position in new[idx]["question"]["question"]
        assert new[idx]["question"]["question"].endswith(original[idx]["question"]["question"])
        new[idx]["question"]["question"] = original[idx]["question"]["question"]
    assert new == original


@pytest.mark.parametrize(
    "text",
    (
        "闭合继电器2第1路",
        "闭合继电器2第1路和面板1第1路，继电器2不动",
        "断开面板1第1路和面板1第2路",
        "继电器2第1路闭合，面板1保持",
        "面板1第1路和继电器2第1路都闭合，还有面板10",
        "继电器2第1路闭合，落地灯第2路断开",
    ),
)
def test_no_ordinal_guess_or_fallback_on_ineligible_input(pair, text):
    arm, room, _ = pair
    assert not arm.eligible(room, text)
    with pytest.raises(ValueError, match="expected_two_contact_mentions"):
        arm.infer(room, text, lambda _: pytest.fail("must not score"))


def test_independent_votes_and_plan_binding(pair):
    arm, room, text = pair
    before = _trace(arm, arm.turn.questions(room, text), ("one", "close:1", "preserve", "named_now"))
    after = _trace(arm, arm.questions(room, text), ("one", "preserve", "open:2", "named_now"))
    old, new = arm.compare(room, text, before, after)
    assert old == arm.h.Decision("write", (("继电器2", "close:1"),), ("面板10",))
    assert new == arm.h.Decision("write", (("面板10", "open:2"),), ("继电器2",))
    for a, b in ((before, before), (after, before), (after, after)):
        with pytest.raises(ValueError, match="response_mismatch"):
            arm.compare(room, text, a, b)
    bad = deepcopy(after)
    bad["votes"][1][0] = "close:1"
    with pytest.raises(ValueError, match="inconsistent_vote"):
        arm.compare(room, text, before, bad)


@pytest.mark.parametrize(("review", "route"), (("hold", "stop"), ("defer", "mentor"), ("observe", "stop")))
def test_role_prompt_cannot_override_turn_review(pair, review, route):
    arm, room, text = pair
    labels = ("one", "preserve", "open:2", review)
    before = _trace(arm, arm.turn.questions(room, text), labels)
    after = _trace(arm, arm.questions(room, text), labels)
    a, b = arm.compare(room, text, before, after)
    assert a == b == arm.h.Decision(route)


def test_score_cannot_change_the_utterance(pair):
    arm, room, text = pair

    def mutate(rows):
        rows[1][0]["用户原话"] += "最后改一下"
        return [], 1

    with pytest.raises(ValueError, match="question_mutated"):
        arm.infer(room, text, mutate)
