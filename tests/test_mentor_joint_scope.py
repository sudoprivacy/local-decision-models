"""An explicit exclusion and a request to leave a lamp alone need different sets."""

from dataclasses import replace

import pytest

from ldm.mentor import joint_power, joint_scope

CATALOG = ("台灯1", "顶灯", "柜灯", "射灯")
TEXT = "顶灯不动，台灯1点亮"
SETS = {
    "a": {"台灯1"},
    "b": {"顶灯"},
    "r": {"柜灯", "射灯"},
    "ab": {"台灯1", "顶灯"},
    "ar": {"台灯1", "柜灯", "射灯"},
    "br": {"顶灯", "柜灯", "射灯"},
    "abr": set(CATALOG),
}


def vote(joint, group="a", action="+"):
    questions = joint_scope.questions(TEXT, CATALOG, joint=joint)
    chosen = [group + action] * 2 if joint else [group, group, action]
    calls = []

    def run(rows):
        calls.append(rows)
        assert rows == [(s, q) for s, q, _ in questions]
        assert all("gold" not in q and s["用户原话"] == TEXT for s, q in rows)
        assert rows[0][0]["登记灯具"] == rows[1][0]["登记灯具"][::-1]
        assert all(1 < len(q["options"]) <= 16 for _, q in rows)
        assert all(len(set(q["options"])) == len(q["options"]) for _, q in rows)
        assert all(questions[0][2].index(key) != questions[1][2].index(key) for key in questions[0][2])
        return [
            [int(key == answer) for key in codes]
            for (_, _, codes), answer in zip(questions, chosen, strict=True)
        ], 20

    ballot = joint_scope.score(TEXT, CATALOG, run, joint=joint)
    assert len(calls) == 1 and tuple(chosen) == ballot.votes
    return ballot


@pytest.mark.parametrize("joint", [True, False])
@pytest.mark.parametrize("group", SETS)
@pytest.mark.parametrize("action", ["+", "-"])
def test_full_catalog_effects_require_consistent_views(joint, group, action):
    result = joint_scope.proposal(TEXT, CATALOG, vote(joint, group, action), joint=joint)
    assert set(result) == set(CATALOG)
    assert {k for k, v in result.items() if v == "preserve"} == set(CATALOG) - SETS[group]
    assert {result[k] for k in SETS[group]} == {"on" if action == "+" else "off"}


@pytest.mark.parametrize("joint", [True, False])
def test_mismatched_order_and_stale_or_ambiguous_ballots_stop(joint):
    v = vote(joint)
    for text, names in [(TEXT + "。", CATALOG), (TEXT, CATALOG[::-1])]:
        with pytest.raises(ValueError, match="mismatched_scope_ballot"):
            joint_scope.proposal(text, names, v, joint=joint)
    for choice in (None, "stop", "b+" if joint else "b"):
        bad = replace(v, votes=(choice, *v.votes[1:]))
        assert joint_scope.proposal(TEXT, CATALOG, bad, joint=joint) is None
    for invalid in [v.votes[:-1], (*v.votes, "stop"), ("bad", *v.votes[1:])]:
        with pytest.raises(ValueError, match="mismatched_scope_ballot"):
            joint_scope.proposal(TEXT, CATALOG, replace(v, votes=invalid), joint=joint)
    with pytest.raises(ValueError, match="mismatched_scope_ballot"):
        joint_scope.proposal(TEXT, CATALOG, v, joint=not joint)


@pytest.mark.parametrize("direction", [None, "stop"])
def test_scope_without_direction_is_not_an_action(direction):
    v = replace(vote(False), votes=("a", "a", direction))
    assert joint_scope.proposal(TEXT, CATALOG, v, joint=False) is None


@pytest.mark.parametrize(
    "raw,names",
    [
        ("台灯10打开，顶灯不动", CATALOG),
        (TEXT, CATALOG[:2]),
        (TEXT, ("台灯", "台灯1", "顶灯")),
        ("开台灯1", CATALOG),
        ("打开台灯1，顶灯和射灯别动", CATALOG),
    ],
)
def test_unbound_catalog_does_not_reach_scorer(raw, names):
    with pytest.raises(ValueError):
        joint_scope.score(raw, names, lambda _: pytest.fail("must reject before scoring"), joint=False)


def test_shared_batch_scoring_does_not_relax_other_two_view_tasks():
    rows = joint_scope.questions(TEXT, CATALOG, joint=False)
    with pytest.raises(ValueError, match="expected_two_views"):
        joint_power.score_views(CATALOG, rows, lambda _: pytest.fail("third row"))

    def mutate(batch):
        batch[-1][0]["用户原话"] = "another turn"
        return [[1] * len(q["options"]) for _, q in batch], 5

    with pytest.raises(ValueError, match="invalid_score_response"):
        joint_scope.score(TEXT, CATALOG, mutate, joint=False)
