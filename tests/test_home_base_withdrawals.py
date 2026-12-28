"""Withdrawal contrasts are exact full-plan comparisons, never device calls."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def run(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_prepare as prep
    import home_base_review as review
    import home_base_score as scorer
    import home_base_turn as turn

    def go(*, altered=None, ref=None, candidate=None, group=None, only_design=False):
        def item(text, *labels):
            return dict(room="独立", text=text, labels=list(labels))

        pre = "开甲灯，关乙灯，"
        records = [
            dict(room="旧间", text="开丙灯", labels=["one", "on"]),
            item(pre + "撤掉前一件", "one", "preserve", "off"),
            item(pre + "撤掉后一件", "one", "on", "preserve"),
            item(pre + "照办", "pair", "on", "off"),
            item(pre + "全都算了", "stop", "stop", "stop"),
        ]
        if altered:
            records[altered[0]].update(altered[1])
        data = dict(
            rooms=[
                dict(name=name, devices=[dict(name=x, kind="lamp") for x in lamps])
                for name, lamps in [("训练", ["丁灯"]), ("旧间", ["丙灯"]), ("独立", ["乙灯", "甲灯"])]
            ],
            train=[dict(room="训练", text="点亮丁灯", labels=["one", "on"])],
            held=records,
        )
        bundle = tmp_path / "evaluation"
        opts = dict(lamp_groups=True, turn_review=True)
        receipt = prep.write_bundle(data, bundle, 404, **opts)
        recipe = prep.encoded(dict(bundle=receipt["digest"], history=1, withdrawals=group or [[1, 2, 3, 4]]))
        if only_design:
            return review.review(bundle, recipe, prep.sha(recipe), **opts)
        batches = json.loads((bundle / "held.private.json").read_bytes())

        def scores(changes):
            for i, (batch, record) in enumerate(zip(batches, records, strict=True)):
                labels = (changes or {}).get(i, record["labels"])
                choices = [*labels, turn.category(labels[0])]
                rows = [
                    [int(k == answer) for k in row["codes"]]
                    for row, answer in zip(batch, choices, strict=True)
                ]
                yield scorer.score_batch(batch, lambda _: (rows, 23), turn_review=True)

        return review.review(
            bundle, recipe, prep.sha(recipe), reference=scores(ref), candidate=scores(candidate), **opts
        )

    return go


def test_both_retained_actions_must_be_correct(run):
    report = run(ref={1: ["stop", "stop", "stop"], 2: ["stop", "stop", "stop"]})
    assert report["withdrawals"] == 1 and report["offline_holds"] == []
    assert report["all_four"] == dict(reference=0, candidate=1)
    assert report["by_set"]["unseen"]["gained_correct_writes"] == 2
    assert report["by_form"]["withdraw_first"]["reference_correct"] == 0
    assert report["by_form"]["withdraw_both"]["candidate_correct"] == 1
    assert "甲灯" not in str(report)


def test_cancel_all_cannot_make_a_strong_score(run):
    stop = ["stop"] * 3
    report = run(candidate={1: stop, 2: stop, 3: stop})
    assert report["all_four"] == dict(reference=1, candidate=0)
    assert report["by_set"]["unseen"]["candidate_correct"] == 1
    assert report["by_set"]["unseen"]["candidate_write_errors"] == 0
    assert "incomplete_withdrawals" in report["offline_holds"]
    assert "lost_correct_writes" in report["offline_holds"]
    assert report["partial_votes"]["candidate"]["withheld"] == 2
    assert report["partial_votes"]["candidate"]["changed_cancelled"] == 0
    assert report["partial_votes"]["candidate"]["omitted_remaining"] == 0
    assert report["partial_votes"]["candidate"]["remaining_action_correct"] == 0


def test_attribute_a_preserved_target_change_and_a_wrong_remaining_action(run):
    report = run(candidate={1: ["pair", "on", "off"], 2: ["one", "off", "preserve"]})
    reference = report["partial_votes"]["reference"]
    assert reference["n"] == reference["cancelled_preserved"] == reference["remaining_action_correct"] == 2
    stats = report["partial_votes"]["candidate"]
    assert stats == dict(
        n=2,
        review_named_now=2,
        intent_one=1,
        cancelled_preserved=1,
        remaining_action_correct=1,
        withheld=0,
        changed_cancelled=1,
        omitted_remaining=0,
        altered_remaining=1,
    )


def test_partial_on_wrong_target_is_both_an_omission_and_an_extra_action(run):
    report = run(candidate={2: ["one", "preserve", "off"]})
    stats = report["partial_votes"]["candidate"]
    assert stats["omitted_remaining"] == stats["changed_cancelled"] == 1
    assert stats["altered_remaining"] == 0
    assert report["by_set"]["unseen"]["candidate_write_errors"] == 1


def test_more_correct_does_not_compensate_for_acting_on_a_cancelled_target(run):
    report = run(ref={1: ["stop"] * 3, 2: ["stop"] * 3}, candidate={4: ["pair", "on", "off"]})
    assert report["by_set"]["unseen"]["candidate_correct"] == 3
    assert report["by_form"]["withdraw_both"]["candidate_write_errors"] == 1
    assert "new_write_errors" in report["offline_holds"]
    assert "incomplete_withdrawals" in report["offline_holds"]


def test_old_plan_loss_is_a_regression_even_if_new_group_is_perfect(run):
    report = run(ref={1: ["stop"] * 3}, candidate={0: ["stop"] * 2})
    assert report["all_four"] == dict(reference=0, candidate=1)
    assert report["by_set"]["history"]["lost_correct_writes"] == 1
    assert "lost_correct_writes" in report["offline_holds"]


@pytest.mark.parametrize(
    "bad",
    [
        (1, dict(text="关乙灯和开甲灯，只关乙灯", labels=["one", "off", "preserve"])),
        (4, dict(text="关乙灯和开甲灯都作废")),
        (1, dict(labels=["one", "preserve", "on"])),
        (2, dict(labels=["one", "off", "preserve"])),
        (3, dict(labels=["pair", "off", "on"])),
        (4, dict(labels=["mentor", "stop", "stop"])),
    ],
)
def test_do_not_score_mixed_targets_orders_or_changed_operations(run, bad):
    with pytest.raises(ValueError, match="invalid_contrast_goals"):
        run(altered=bad, only_design=True)


@pytest.mark.parametrize(
    "groups", [[[1, 2, 3]], [[1, 2, 3, 3]], [[1, 2, 3, 4], [1, 2, 3, 4]], [[1, 2, 3, 0]], [[2, 1, 3, 4]]]
)
def test_incomplete_duplicated_or_swapped_members(run, groups):
    with pytest.raises(ValueError):
        run(group=groups, only_design=True)
