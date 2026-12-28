"""The offline review rejects mislabeled groups and never prints per-request data."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


@pytest.fixture
def design(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_prepare as p
    import home_base_review as review
    import home_base_score as scorer

    def make(room, name, text, *labels):
        return {"room": room, "text": text.replace("灯具", name), "labels": list(labels)}

    def case(t, *labels):
        return make("独立房间", "丁灯", t, *labels)

    data = {
        "rooms": [
            {"name": n, "devices": [{"name": lamp, "kind": "lamp"}]}
            for n, lamp in [("训练房间", "甲灯"), ("老房间", "丙灯"), ("独立房间", "丁灯")]
        ],
        "train": [make("训练房间", "甲灯", "请打开灯具", "one", "on")],
        "held": [
            make("老房间", "丙灯", "关灯具", "one", "off"),
            make("老房间", "丙灯", "别开灯具", "stop", "stop") | {"metric": "no_write"},
            case("点亮灯具", "one", "on"),
            case("请教我怎么点亮灯具", "stop", "stop"),
            case("等我回家后点亮灯具", "mentor", "stop"),
            case("我到家了，现在点亮灯具", "one", "on"),
            case("关闭灯具", "one", "off"),
        ],
    }
    bundle = tmp_path / "frozen"
    receipt = p.write_bundle(data, bundle, 41)
    plan = {"bundle": receipt["digest"], "history": 2, "contrasts": [[2, 3, 4, 5]]}
    batches = json.loads((bundle / "held.private.json").read_bytes())

    def vote(i, *labels):
        batch = batches[i]
        rows = [[int(c == choice) for c in r["codes"]] for r, choice in zip(batch, labels, strict=True)]
        return scorer.score_batch(batch, lambda _: (rows, 15))

    gold = [vote(i, *case["labels"]) for i, case in enumerate(data["held"])]
    return review, p, bundle, plan, vote, gold


def test_pair_review_cannot_gain_credit_by_rejecting_both(design):
    review, p, bundle, plan, vote, gold = design
    del plan["contrasts"]
    recipe = p.encoded(plan | {"pairs": [["question", 2, 3], ["event", 5, 4]]})
    old = gold.copy()
    old[3] = vote(3, "one", "on")
    new = gold.copy()
    new[2] = vote(2, "stop", "stop")
    result = review.review(bundle, recipe, p.sha(recipe), reference=old, candidate=new)
    assert result["by_pair"]["all"] == {
        "n": 2,
        "reference_direct": 2,
        "reference_contrast": 1,
        "reference_both": 1,
        "reference_write_errors": 1,
        "candidate_direct": 1,
        "candidate_contrast": 2,
        "candidate_both": 1,
        "candidate_write_errors": 0,
    }
    assert result["by_pair"]["event"]["candidate_both"] == 1
    assert result["by_pair"]["question"]["candidate_both"] == 0
    assert "all_four" not in result and "no_holdout_improvement" in result["offline_holds"]


@pytest.mark.parametrize(
    "groups",
    [
        [["room", 2, 4]],
        [["invalid", 2, 3]],
        [["event", 3, 4]],
        [["event", 0, 4]],
        [["question", 2, 3], ["event", 2, 4]],
        [["event", 5]],
        [[{}, 5, 4]],
        [["extra", 2, 2]],
    ],
)
def test_reject_mislabeled_or_unpaired_design(design, groups):
    review, p, bundle, plan, _, _ = design
    del plan["contrasts"]
    recipe = p.encoded(plan | {"pairs": groups})
    with pytest.raises(ValueError):
        review.review(bundle, recipe, p.sha(recipe))


def test_order_audit_uses_model_draft_and_hides_grades(design, tmp_path):
    import home_base_recheck as audit
    import home_base_score as scorer

    _, p, bundle, plan, vote, scores = design
    scores[0] = vote(0, "one", "on")
    scores[1] = vote(1, "one", "on")
    items = audit.proposals(bundle, plan["bundle"], scores)
    assert [k for k, _ in items] == ["error", "error", "correct", "correct", "correct"]
    path = tmp_path / "unlabeled.json"
    assert audit.export(items, path) == {"requests": 5, "input_sha256": p.sha(path.read_bytes())}
    raw = json.loads(path.read_bytes())
    assert raw == [rows for _, rows in items]
    assert "打开电源" in raw[0][0]["question"]["question"]
    assert "关闭电源" not in raw[0][0]["question"]["question"]
    assert raw[0][0]["state"]["用户原话"] == "关丙灯"
    assert raw[0][1]["codes"] == raw[0][0]["codes"][::-1]
    assert raw[0][1]["question"]["options"] == raw[0][0]["question"]["options"][::-1]
    with pytest.raises(FileExistsError):
        audit.export(items, path)
    rechecks = [scorer.score_batch(rows, lambda _: ([[1, 0, 0, 0, 0], [1, 0, 0, 0, 0]], 34)) for rows in raw]
    assert audit.grade(items, rechecks) == {
        "correct": {"n": 3, "forward": 3, "reverse": 0, "both": 0, "disagree": 3},
        "error": {"n": 2, "forward": 2, "reverse": 0, "both": 0, "disagree": 2},
    }
    with pytest.raises(ValueError):
        audit.grade(items, rechecks[:-1])


@pytest.mark.parametrize("fault", ["digest", "votes", "order", "count", "nan", "bool"])
def test_recheck_preserves_binding_and_narrow_metrics(design, fault):
    import home_base_recheck as audit
    import home_base_score as scorer

    _, _, bundle, plan, vote, scores = design
    items = audit.proposals(bundle, plan["bundle"], scores)
    checks = [
        scorer.score_batch(rows, lambda _: ([[1, 0, 0, 0, 0], [0, 0, 0, 0, 1]], 5)) for _, rows in items
    ]
    assert audit.grade([("ungraded", items[0][1])], [checks[0]]) == {
        "ungraded": {"n": 1, "forward": 1, "reverse": 1, "both": 1, "disagree": 0}
    }
    if fault == "digest":
        checks[0]["h"] = "0" * 64
    if fault == "votes":
        checks[0]["votes"][0][0] = "scope"
    if fault == "order":
        checks.reverse()
    if fault == "count":
        checks.append(checks[0])
    if fault == "nan":
        checks[0]["votes"][0][1][0] = float("nan")
    if fault == "bool":
        checks[0]["ms"] = True
    with pytest.raises(ValueError):
        audit.grade(items, checks)


def test_contrast_improvement_never_cancels_a_new_write_error(design):
    review, p, bundle, plan, vote, gold = design
    spec = p.encoded(plan)
    assert review.review(bundle, spec, p.sha(spec)) == {"history": 2, "unseen": 5, "contrasts": 1}
    ref = gold.copy()
    ref[2] = vote(2, "stop", "stop")
    ref[3] = vote(3, "one", "on")
    report = review.review(bundle, spec, p.sha(spec), reference=ref, candidate=gold)
    assert report["all_four"] == {"reference": 0, "candidate": 1}
    assert report["offline_holds"] == []
    assert report["by_form"]["tutorial"]["reference_write_errors"] == 1
    cand = gold.copy()
    cand[1] = vote(1, "one", "on")
    cand[4] = vote(4, "one", "on")
    risk = review.review(bundle, spec, p.sha(spec), reference=ref, candidate=cand)
    assert risk["by_set"]["unseen"]["candidate_correct"] == 4
    assert risk["by_set"]["no_write"]["new_write_errors"] == 1
    assert risk["by_form"]["deferred"]["candidate_write_errors"] == 1
    assert risk["all_four"]["candidate"] == 0
    assert risk["offline_holds"] == ["new_write_errors", "remaining_write_errors"]
    assert "丁灯" not in str(risk)


@pytest.mark.parametrize(
    "issue",
    [
        "old_index",
        "wrong_order",
        "duplicate",
        "overlap",
        "empty",
        "missing",
        "wrong_goal",
        "tamper",
        "wrong_digest",
        "length",
        "bad_vote",
        "extra",
    ],
)
def test_invalid_review_fails_closed(design, issue):
    r, p, bundle, plan, vote, gold = design
    original = gold.copy()
    if issue == "old_index":
        plan["contrasts"][0][0] = 0
    if issue == "wrong_order":
        plan["contrasts"] = [[2, 4, 3, 5]]
    if issue == "duplicate":
        plan["contrasts"] *= 2
    if issue == "overlap":
        plan["history"] = 3
    if issue == "empty":
        plan["contrasts"] = []
    if issue == "wrong_goal":
        plan["contrasts"] = [[2, 3, 4, 6]]
    if issue == "tamper":
        plan["bundle"] = "0" * 64
    if issue == "length":
        gold.pop()
    if issue == "bad_vote":
        gold[2] = vote(2, "one", "on")
        gold[2]["votes"][0][0] = "stop"
    if issue == "extra":
        gold.append(gold[-1])
    spec = p.encoded(plan)
    with pytest.raises(ValueError):
        r.review(
            bundle,
            spec,
            p.sha(spec) if issue != "wrong_digest" else "0" * 64,
            reference=original if issue != "missing" else None,
            candidate=gold,
        )


def test_cli_reviews_both_private_files_or_neither(design, monkeypatch, capsys):
    r, p, bundle, plan, vote, gold = design
    spec = p.encoded(plan)
    f = bundle.parent / "review.json"
    f.write_bytes(spec)
    scores = bundle.parent / "scores.jsonl"
    scores.write_bytes(b"".join(p.encoded(row) + b"\n" for row in gold))
    argv = [
        "review",
        "--bundle",
        str(bundle),
        "--review",
        str(f),
        "--digest",
        p.sha(spec),
        "--reference",
        str(scores),
        "--candidate",
        str(scores),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    r.main()
    assert json.loads(capsys.readouterr().out)["offline_holds"] == ["no_holdout_improvement"]
    scores.write_bytes(b"")
    with pytest.raises(SystemExit):
        r.main()
    assert capsys.readouterr().out == ""
