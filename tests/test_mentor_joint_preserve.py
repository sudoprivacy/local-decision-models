"""Keep the requested end state distinct from leaving the switch alone."""

import json
from dataclasses import replace

import pytest

from ldm.mentor import joint_power
from ldm.mentor import joint_preserve as task

CATALOG = ("床头灯", "吊灯", "台灯")
TEXT = "台灯打开，床头灯不用调"


def scores(rows, codes):
    return [[int(choice == vote) for choice in row[2]] for row, vote in zip(rows, codes, strict=True)]


@pytest.mark.parametrize("catalog", [CATALOG, CATALOG[::-1]])
@pytest.mark.parametrize("first", ["床头灯", "台灯"])
@pytest.mark.parametrize("action", ["on", "off"])
def test_both_views_name_the_same_lamps_with_different_answer_slots(catalog, first, action):
    other = "床头灯" if first == "台灯" else "台灯"
    text = f"把{first}{'点亮' if action == 'on' else '关闭'}，{other}不用调"
    expected = {first: action, other: "preserve"}
    rows = task.questions(text, catalog)
    training = task.training_rows(text, catalog, expected)
    columns = []
    answers = []
    for (state, question, keys), row in zip(rows, training, strict=True):
        assert json.loads(row["state"]) == state and state["用户原话"] == text
        assert "gold" not in question and len(set(question["options"])) == 5
        column = row["questions"][0]["gold"]
        columns.append(column)
        answers.append(keys[column])
        option = question["options"][column].split("，")
        change = ("打开" if action == "on" else "关闭") + first
        assert set(option) == {change, "保持原样不调整" + other}
        assert all(part.endswith(name) for part, name in zip(option, state["两盏灯"], strict=True))
    assert columns[0] != columns[1] and answers[0] == answers[1]
    assert rows[0][0]["两盏灯"] == rows[1][0]["两盏灯"][::-1]
    ballot = task.score(text, catalog, lambda _: (scores(rows, answers), 30))
    assert task.proposal(text, catalog, ballot) == expected


@pytest.mark.parametrize(
    "goals",
    [None, {}, {"台灯": "on"}, {"台灯": "on", "床头灯": "off"}, {"床头灯": "preserve", "台灯": "preserve"}],
)
def test_missing_or_incompatible_labels_are_not_negative_examples(goals):
    with pytest.raises(ValueError):
        task.training_rows(TEXT, CATALOG, goals)


def test_opposite_votes_ties_or_changed_input_cannot_produce_a_plan():
    rows = task.questions(TEXT, CATALOG)
    for pair in (("stop", "stop"), ("=+", "+="), ("=+", None)):
        ballot = task.score(TEXT, CATALOG, lambda _: (scores(rows, pair), 0))
        assert task.proposal(TEXT, CATALOG, ballot) is None
    answer = task.score(TEXT, CATALOG, lambda _: (scores(rows, ("=+", "=+")), 0))
    for raw, lamps in [(TEXT + "。", CATALOG), (TEXT, CATALOG[::-1])]:
        with pytest.raises(ValueError, match="mismatched_ballot"):
            task.proposal(raw, lamps, answer)
    other_task = joint_power.score(TEXT, CATALOG, lambda _: ([[1, 0, 0, 0, 0]] * 2, 0))
    with pytest.raises(ValueError, match="mismatched_ballot"):
        task.proposal(TEXT, CATALOG, other_task)


def test_native_double_power_frame_and_preservation_frames_remain_different():
    assert {k for k in task.questions(TEXT, CATALOG)[0][2]} == {"stop", "+=", "-=", "=+", "=-"}
    assert set(joint_power.questions(TEXT, CATALOG)[0][2]) == {"stop", "++", "+-", "-+", "--"}
    with pytest.raises(ValueError):
        task.questions("灯带10开，台灯别动", ["灯带1", "台灯"])
    with pytest.raises(ValueError):
        task.questions("其余要求，台灯别动", ["台灯", "其余要求"])


@pytest.mark.parametrize("direction, choice, action", [(True, "=+", "on"), (False, "=-", "off")])
def test_reviews_must_match_both_roles_and_cover_the_whole_utterance(direction, choice, action):
    text = TEXT if direction else TEXT.replace("打开", "关闭")
    rows = task.questions(text, CATALOG)
    ballot = task.score(text, CATALOG, lambda _: (scores(rows, (choice, choice)), 2))
    review = {
        "power": {"target": "台灯", "power": direction},
        "inventory": True,
        "roles": True,
        "when": True,
        "named": {"台灯": "打开" if direction else "关闭", "床头灯": "保持", "其余要求": "无"},
        "alias": {"步骤": [{"设备": "台灯", "动作": action, "值": None}], "保持原状": ["床头灯"]},
    }
    seen = []

    def independent(raw):
        seen.append(raw)
        return review

    assert task.compare(text, CATALOG, ballot, independent) == {"台灯": action, "床头灯": "preserve"}
    assert task.compare(text, CATALOG, replace(ballot, votes=("stop", "stop")), independent) is None
    assert seen == [text]
    for key in review:
        assert (
            task.compare(text, CATALOG, ballot, lambda _: {k: v for k, v in review.items() if k != key})
            is None
        )
    for mismatch in [
        {"when": False},
        {"inventory": False},
        {"roles": 1},
        {"error": "timeout"},
        {"power": {"target": "台灯", "power": int(direction)}},
        {"power": {"target": "床头灯", "power": direction}},
        {"named": review["named"] | {"其余要求": "时序"}},
        {"named": review["named"] | {"床头灯": "打开"}},
        {"alias": review["alias"] | {"保持原状": []}},
        {"alias": review["alias"] | {"步骤": [{"设备": "台灯", "动作": action, "值": 5}]}},
    ]:
        assert task.compare(text, CATALOG, ballot, lambda _: review | mismatch) is None


@pytest.mark.parametrize("fields", [{"elapsed_ms": -1}, {"elapsed_ms": False}, {"votes": ("=+",)}])
def test_malformed_ballot_cannot_trigger_a_second_review(fields):
    rows = task.questions(TEXT, CATALOG)
    answer = task.score(TEXT, CATALOG, lambda _: (scores(rows, ("=+", "=+")), 5))
    with pytest.raises(ValueError, match="mismatched_ballot"):
        task.compare(TEXT, CATALOG, replace(answer, **fields), lambda _: pytest.fail("unexpected review"))


def test_context_study_retains_all_surrounding_terms_and_never_invents_a_plan():
    seen = []

    def complete(prompt, source, schema, limit):
        seen.append(json.loads(source))
        return '{"类别":"时机"}'

    assert task.context_vote("晚点" + TEXT, CATALOG, complete) == "时机"
    assert seen == [{"原话": "晚点Y打开，X不用调"}]
    with pytest.raises(ValueError, match="ambiguous_alias"):
        task.context_vote("X区" + TEXT, CATALOG, complete)
    rows = task.questions(TEXT, CATALOG)
    no = task.score(TEXT, CATALOG, lambda _: (scores(rows, ("stop", "stop")), 3))

    def unused(*args):
        pytest.fail("unexpected review")

    assert task.compare_context(TEXT, CATALOG, no, unused, unused) is None
