from copy import deepcopy
from hashlib import sha256
import json

import pytest

from joint_lamp_decision import model_request
from lamp_plan_review import assess, proposal, review_views, supervised
from lamp_reference_partitions import paired_questions
from prepare_lamp_plan_review import bundle, examples


def simulate(item):
    answers = []
    for roster in [item["names"], item["names"][::-1]]:
        row = supervised(item["text"], roster, item["scope"],
                         item["want"] if roster == item["names"] or not item["want"] else item["want"][::-1],
                         item["targets"], item["action"])
        answers.append([{"probs": [float(j == q["gold"]) for j in range(len(q["options"]))]}
                        for q in row["questions"]])
    return answers


def judge(item, answers):
    return assess(item["text"], item["names"], item["targets"], item["action"], answers)


def test_disjoint_reproducible_rooms():
    train = list(examples(False))
    held = list(examples(True))
    assert not {n for r in train for n in r["names"]}.intersection(n for r in held for n in r["names"])
    assert not {r["text"] for r in train}.intersection(r["text"] for r in held)
    result = bundle()
    assert bundle() == result
    cfg = json.loads(result["design.json"])
    assert cfg["train"] == sha256(result["train.jsonl"]).hexdigest()
    assert cfg["held"] == sha256(result["held.private.json"]).hexdigest()
    assert len(result["train.jsonl"].splitlines()) == len(train) == 320
    assert json.loads(result["held.private.json"]) == held and len(held) == 294
    with pytest.raises(ValueError):
        bundle([train[0]])


def test_proposal_is_last_and_never_contains_the_answer():
    for r in [*examples(False), *examples(True)]:
        roster = r["names"]
        before = paired_questions(r["text"], roster)
        after = review_views(r["text"], roster, r["targets"], r["action"])
        for b, a in zip(before, after, strict=True):
            assert a["messages"] == b["messages"]
            for k in ("kinds", "questions", "options"):
                assert a[k][:-1] == b[k]
        train = supervised(**{k: v for k, v in r.items() if k != "case"})
        assert model_request(train) == after[0]
        assert judge(r, simulate(r))["consistent"] == (r["case"] == "exact")


def test_require_the_entire_plan_even_if_last_vote_accepts_it():
    for r in examples(True):
        if r["case"] == "exact":
            continue
        replies = simulate(r)
        for v in replies:
            v[-1] = {"probs": [1, 0]}
        assert judge(r, replies) == {"stable": r["want"], "agree": True, "match": False, "consistent": False}


@pytest.mark.parametrize("targets", [["a"], ["a", "a"], ["a", "unknown"]])
def test_no_partial_identification(targets):
    with pytest.raises(ValueError):
        proposal(["a", "b"], targets, "turn_on")


def test_ties_absent_views_or_invalid_probabilities_do_not_validate_a_plan():
    item = next(examples(False))
    pair = simulate(item)
    assert judge(item, pair)["consistent"]
    with pytest.raises(ValueError):
        judge(item, pair[:1])
    for bad in [[0.3, 0.2], [-1, 2], [True, False], [float("nan"), 1]]:
        changed = deepcopy(pair)
        changed[1][-1]["probs"] = bad
        with pytest.raises(ValueError):
            judge(item, changed)
    pair[0][-1]["probs"] = [.5, .5]
    assert not judge(item, pair)["consistent"]


def test_contrast_selects_only_the_pinned_role(monkeypatch):
    import home_partition_vote as hp

    monkeypatch.setattr(hp, "checked_checkpoint", lambda path, digest: path)
    monkeypatch.setattr(hp, "_review_engine", lambda e, a, paths: lambda pair, role: paths[role].name)
    compare = hp.load_plan_contrast(None, None, ("old", "a"), ("new", "b"))
    assert compare([1, 2], trained=True) == "new"
    assert compare([1, 2], trained=False) == "old"
    with pytest.raises(ValueError):
        compare([1, 2], trained=1)
    with pytest.raises(ValueError):
        hp.load_plan_contrast(None, None, ("old", "a"), ("old", "a"))


def test_missing_or_repeated_arm_is_not_a_result():
    from evaluate_lamp_proposals import compare, summarize

    items = list(examples(False))[:2]
    calls = []

    def fake(inputs, *, trained):
        index = len(calls) // 2
        calls.append(trained)
        return simulate(items[index])

    rows = list(compare(items, fake))
    assert calls == [False, True, True, False]
    expected = {r["case"]: 1 for r in items}
    got = summarize(rows, expected)
    assert got["parent"]["consistent"] == got["trained"]["consistent"] == {"exact": 1}
    for values in (rows[:-1], rows + rows[:1], [dict(rows[0], consistent=False)] + rows[1:],
                   [dict(rows[0], ix=5)] + rows[1:]):
        with pytest.raises(ValueError):
            summarize(values, expected)


def test_old_and_new_review_have_matching_input_order(tmp_path):
    from evaluate_lamp_proposals import run

    sample = next(examples(True))
    cases = []

    def fake(inputs, *, trained):
        cases.append(deepcopy(inputs))
        assert "gold" not in json.dumps(inputs)
        return simulate(sample)

    path = tmp_path / "evaluation.jsonl"
    run([sample], path, fake, {"exact": 1})
    assert cases[0] == cases[1]
    assert len(path.read_text().splitlines()) == 2
    assert sample["text"] not in path.read_text()
    with pytest.raises(FileExistsError):
        run([sample], path, fake, {"exact": 1})
