"""Counterfactual prompt generation, readout alignment and exact member-level scoring."""

import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from evaluate_paired_lamp_turns import classify, pair_counts, paired_questions, score_views
from prepare_paired_lamp_turns import canonical, freeze_pairs, paired_turns


def outputs(members, scope=0):
    def one_hot(i, n):
        return {"probs": [float(i == j) for j in range(n)]}
    return [one_hot(scope, 4)] + [one_hot(".+-".index(x), 3) for x in members]


@pytest.mark.parametrize("held,size", [(False, 256), (True, 144)])
def test_suffix_is_the_only_change(held, size):
    rows = list(paired_turns(held=held))
    assert len(rows) == size == len({r["text"] for r in rows})
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        assert b == {**a, "text": a["text"] + "。"}
        assert len(a["names"]) == len(set(a["names"]))
        if a["scope"] == 0:
            assert len(a["want"]) == len(a["names"])
            assert set(a["want"]) <= set("+-.") and set(a["want"]) != {"."}
        else:
            assert a["want"] is None
    assert {r["scope"] for r in rows} == {0, 1, 2, 3}


def test_training_and_new_inventory_are_disjoint():
    train, held = [list(paired_turns(held=held)) for held in (False, True)]
    assert not {n for x in train for n in x["names"]} & {n for x in held for n in x["names"]}
    assert not {canonical(x["text"]) for x in train} & {canonical(x["text"]) for x in held}


def test_no_silent_overlap_or_replacing_prior_run(tmp_path):
    dest = tmp_path / "corpus"
    example = next(paired_turns(held=False))
    with pytest.raises(ValueError, match="overlaps"):
        freeze_pairs(dest, [{"text": example["text"] + "！"}])
    assert not dest.exists()
    manifest = freeze_pairs(dest)
    with pytest.raises(FileExistsError):
        freeze_pairs(dest)
    assert manifest["examples"] == 4 * manifest["steps"]
    assert json.loads((dest / "design.json").read_bytes()) == manifest
    for k, name in [("train", "train.jsonl"), ("held", "held.private.json")]:
        assert hashlib.sha256((dest / name).read_bytes()).hexdigest() == manifest[k]
    expected = list(paired_turns(held=False))
    for record, ref in zip(map(json.loads, (dest / "train.jsonl").read_bytes().splitlines()), expected, strict=True):
        state = json.loads(record["state"])
        assert state["员工原话"] == ref["text"]
        assert state["可直接开关的房间灯具"] == ref["names"]
        assert sorted(map(len, state["同类灯具及完整成员"].values())) == [len(ref["names"]) - 2]
        scope, *rest = (q["gold"] for q in record["questions"])
        assert scope == ref["scope"]
        if not scope:
            assert "".join(".+-"[i] for i in rest) == ref["want"]
        else:
            assert rest == []


def test_original_text_is_not_canonicalized_at_inference():
    names = ["主光", "天光2", "天光1"]
    text = "  关主光，开天光。\n"
    left, right = paired_questions(text, names)
    for request, order in [(left, names), (right, names[::-1])]:
        state = json.loads(request["messages"][0]["content"])
        assert state["员工原话"] == text
        assert state["可直接开关的房间灯具"] == order
        assert state["同类灯具及完整成员"] == {"天光": ["天光1", "天光2"]}
        assert "gold" not in request
        assert len(request["questions"]) == len(order) + 1


def test_order_and_scope_veto_and_ties():
    names = ["a", "b", "c"]
    ok = score_views(names, [outputs("+.-"), outputs("-.+")])
    assert ok["stable"] == "+.-" and not ok["order_changed"]
    for reverse in [outputs("+.-"), outputs("-.+", 2)]:
        result = score_views(names, [outputs("+.-"), reverse])
        assert result["stable"] is None and result["order_changed"]
    tie = outputs("+.-")
    tie[2]["probs"] = [0.5, 0.5, 0]
    assert score_views(names, [tie, outputs("-.+")])["stable"] is None
    with pytest.raises(ValueError, match="Both"):
        score_views(names, [outputs("..+")])


def test_pairs_require_all_targets_and_preserve_negatives():
    rows = list(paired_turns(held=True))
    feedback = [{"stable": r["want"]} for r in rows]
    good = pair_counts(rows, feedback)
    assert good["both_exact"] == good["active_pairs"] == 42
    assert good["passive_pairs"] == 30 and good["either_false_positive"] == 0
    feedback[0]["stable"] = None
    feedback[14]["stable"] = "++++"
    broken = pair_counts(rows, feedback)
    assert broken["both_exact"] == 41 and broken["different"] == 2
    assert broken["either_false_positive"] == 1
    with pytest.raises(ValueError, match="Unmatched"):
        pair_counts(rows[::-1], feedback)
    with pytest.raises(ValueError, match="Incomplete"):
        pair_counts(rows[:-1], feedback[:-1])


@pytest.mark.parametrize("want,got,category", [
    ("+.-", "+..", "wrong"), ("+.-", "+.-", "exact"), ("+.-", None, "miss"),
    (None, None, "control"), (None, "+++", "false_positive"),
])
def test_strict_scoring(want, got, category):
    assert classify(want, got) == category
