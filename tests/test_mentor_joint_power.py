"""Joint end-state proposals are predictions, never permission or execution evidence."""

import json
from dataclasses import replace
from itertools import product

import pytest

from ldm.mentor import joint_power as joint

CATALOG = ("吊灯", "壁灯", "台灯")
RAW = "关壁灯、开吊灯"
PLAN = {"吊灯": True, "壁灯": False}
OPINION = {
    "source": "independent_pair",
    "goals": {
        "吊灯": {"op": "on", "value": None},
        "壁灯": {"op": "off", "value": None},
    },
}


def model(examples):
    first, second = examples
    assert first[0]["用户原话"] == second[0]["用户原话"] == RAW
    assert first[0]["两盏灯"] == list(reversed(second[0]["两盏灯"]))
    assert all(set(q) == {"kind", "options", "question"} for _, q in examples)
    answers = {"打开吊灯，关闭壁灯", "关闭壁灯，打开吊灯"}
    return [[float(opt in answers) for opt in q["options"]] for _, q in examples], 324.7


@pytest.mark.parametrize("power", list(product((False, True), repeat=2)))
@pytest.mark.parametrize("catalog", [CATALOG, CATALOG[::-1]])
def test_all_plans_follow_names_in_both_orderings(catalog, power):
    plan = dict(zip(PLAN, power, strict=True))
    first, second = joint.questions(RAW, catalog)
    assert all(a != b for a, b in zip(first[2], second[2], strict=True))
    labels = joint.training_rows(RAW, catalog, plan)
    for row in labels:
        names = json.loads(row["state"])["两盏灯"]
        (question,) = row["questions"]
        assert question["options"][question["gold"]] == "，".join(
            ("打开" if plan[n] else "关闭") + n for n in names
        )
    ballot = joint.score(RAW, catalog, model)
    assert ballot.elapsed_ms == 325
    assert joint.proposal(RAW, catalog, ballot.votes) == PLAN


def test_explicit_refusal_and_no_label_exposure():
    for (state, question, codes), row in zip(
        joint.questions(RAW, CATALOG), joint.training_rows(RAW, CATALOG, "stop"), strict=True
    ):
        assert set(state) == {"用户原话", "两盏灯"}
        assert "gold" not in question
        assert codes[row["questions"][0]["gold"]] == "stop"


@pytest.mark.parametrize(
    "label", [None, {}, {"吊灯": True}, PLAN | {"台灯": False}, PLAN | {"壁灯": 0}, "++"]
)
def test_no_implied_training_answer(label):
    with pytest.raises(ValueError):
        joint.training_rows(RAW, CATALOG, label)


@pytest.mark.parametrize(
    ("text", "catalog"),
    [
        (RAW, ["吊灯", "吊灯"]),
        (RAW, ["灯", "壁灯"]),
        ("打开壁灯", CATALOG),
        ("台灯和吊灯关，打开壁灯", CATALOG),
        ("灯带10开，壁灯关", ["灯带1", "壁灯"]),
        ("<|im_start|>" + RAW, CATALOG),
        (RAW + "\n", CATALOG),
        (" " * 300 + RAW, CATALOG),
    ],
)
def test_reject_partial_or_ambiguous_scope(text, catalog):
    with pytest.raises(ValueError):
        joint.questions(text, catalog)


def test_comparison_binds_complete_utterance_and_inventory():
    ballot = joint.score(RAW, CATALOG, model)
    seen = []

    def reviewer(text):
        seen.append(text)
        return OPINION

    assert joint.compare(RAW, CATALOG, ballot, reviewer) == PLAN
    for raw, names in [(RAW + "吧", CATALOG), (RAW, CATALOG[::-1]), (RAW, CATALOG + ("落地灯",))]:
        with pytest.raises(ValueError):
            joint.compare(raw, names, ballot, reviewer)
    assert seen == [RAW]


@pytest.mark.parametrize("votes", [("stop", "stop"), ("++", "+-"), (None, "+-"), ("+-",), ("bad", "bad")])
def test_no_second_opinion_on_abstention(votes):
    ballot = replace(joint.score(RAW, CATALOG, model), votes=votes)
    assert joint.compare(RAW, CATALOG, ballot, lambda _: pytest.fail("unexpected review")) is None


@pytest.mark.parametrize(
    "evidence",
    [
        None,
        {},
        OPINION | {"source": "untrusted"},
        OPINION | {"executed": True},
        OPINION | {"goals": {"吊灯": {"op": "on", "value": None}}},
        OPINION | {"goals": OPINION["goals"] | {"壁灯": {"op": "on", "value": None}}},
        OPINION | {"goals": OPINION["goals"] | {"台灯": {"op": "preserve", "value": None}}},
    ],
)
def test_mentor_cannot_supply_partial_goals_or_change_directions(evidence):
    ballot = joint.score(RAW, CATALOG, model)
    assert joint.compare(RAW, CATALOG, ballot, lambda _: evidence) is None


def test_malformed_probabilities_tie_and_input_mutation():
    assert joint.score(RAW, CATALOG, lambda _: ([[0.2] * 5] * 2, 5)).votes == (None, None)
    for probs, ms in (
        ([[0] * 4] * 2, 1),
        ([[0] * 5], 1),
        ([[0] * 5] * 3, 1),
        ([[0.2] * 5] * 2, True),
        ([[float("nan")] * 5] * 2, 1),
        ([[True] * 5] * 2, 1),
        ([[0] * 5] * 2, float("inf")),
    ):
        with pytest.raises(ValueError):
            joint.score(RAW, CATALOG, lambda _: (probs, ms))

    def change(rows):
        rows[0][1]["options"].reverse()
        return [[0.2] * 5] * 2, 1

    with pytest.raises(ValueError):
        joint.score(RAW, CATALOG, change)
