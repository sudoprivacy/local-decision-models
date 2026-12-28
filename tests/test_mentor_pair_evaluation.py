import hashlib

import pytest

from ldm.mentor.pair_evaluation import Case, compare, repeatability, summarize

WORKER = "e" * 64
ON = dict(op="on", value=None)
OFF = dict(op="off", value=None)
KEEP = dict(op="preserve", value=None)
LEVEL = dict(op="bright", value=45)
ASK = Case("台灯亮度到45%，壁灯关闭", {"台灯": LEVEL, "壁灯": OFF})
REFUSE = Case("举例说明打开台灯关闭壁灯", "stop")
OLDER = Case("壁灯保持，台灯开", "no_dual_power")
OTHER = "f" * 64


def receipt(example, index, goals=None, ms=40):
    evidence = {"source": "independent_pair"}
    if goals is None:
        evidence["reason"] = "incomplete"
    else:
        evidence["goals"] = goals
    return dict(
        index=index,
        run=WORKER,
        digest=hashlib.sha256(example.text.encode()).hexdigest(),
        ms=ms,
        trip=ms + 20,
        client="declined" if goals is None else "opinion",
        evidence=evidence,
    )


def test_whole_plan_binding_and_older_negative_labels():
    pair = {"台灯": ON, "壁灯": KEEP}
    cases = [ASK, REFUSE, OLDER]
    rows = [receipt(OLDER, 2, pair), receipt(ASK, 0, ASK.expected, 10), receipt(REFUSE, 1, ms=100)]
    totals = summarize(cases, rows, worker=WORKER)
    assert totals.requests == 3 and totals.actionable == totals.exact == 1
    assert (totals.stopped, totals.unresolved, totals.should_stop) == (1, 1, 2)
    assert totals.median_ms == 40 and totals.p95_ms == 100
    assert all(c.text not in repr(totals) for c in cases)
    assert ASK.text not in repr(ASK)
    # An explicit refusal must not be credited if any plan is present.
    rows = [
        receipt(ASK, 0, {"台灯": LEVEL, "壁灯": KEEP}),
        receipt(REFUSE, 1, pair),
        receipt(OLDER, 2, {"台灯": ON, "壁灯": OFF}),
    ]
    totals = summarize(cases, rows, worker=WORKER)
    assert (totals.exact, totals.wrong, totals.unwanted, totals.unresolved) == (0, 1, 2, 0)


def test_repeated_rounds_preserve_one_off_failures_even_when_last_round_passes():
    exact = receipt(ASK, 0, ASK.expected)
    stop = receipt(REFUSE, 1)
    unclear = receipt(OLDER, 2, {"壁灯": KEEP, "台灯": ON})
    fail = {k: exact[k] for k in ("index", "run", "digest")} | {"failure": "timeout"}
    first = [fail, receipt(REFUSE, 1, {"壁灯": OFF, "台灯": ON}), unclear]
    second = [stop, receipt(ASK, 0, {"台灯": ON, "壁灯": OFF}), receipt(OLDER, 2)]
    last = [exact, stop, receipt(OLDER, 2)]
    stats = repeatability(iter([ASK, REFUSE, OLDER]), [first, second, last], worker=WORKER)
    assert (stats.rounds, stats.inputs, stats.changed_outcome) == (3, 3, 3)
    assert stats.always_exact == stats.always_stopped == 0
    assert stats.any_wrong == stats.any_unwanted == stats.any_unresolved == stats.any_error == 1
    assert ASK.text not in repr(stats)


def test_repeated_grades_ignore_timing_and_order_but_require_complete_matching_receipts():
    rows = [receipt(ASK, 0, ASK.expected), receipt(REFUSE, 1)]
    other = [rows[1] | {"ms": 70, "evidence": dict(source="independent_pair", reason="order")}, rows[0]]
    stats = repeatability([ASK, REFUSE], [rows, other], worker=WORKER)
    assert (stats.always_exact, stats.always_stopped, stats.changed_outcome) == (1, 1, 0)
    for rounds in ([], [rows], [rows, rows[:1]], [rows, [rows[0] | {"run": OTHER}, rows[1]]]):
        with pytest.raises(ValueError):
            repeatability([ASK, REFUSE], rounds, worker=WORKER)


def test_missing_a_step_or_reversing_a_target_is_not_an_exact_result():
    for change in (
        {"台灯": LEVEL, "壁灯": ON},
        {"台灯": OFF, "壁灯": LEVEL},
        {"台灯": dict(op="bright", value=50), "壁灯": OFF},
    ):
        totals = summarize([ASK], [receipt(ASK, 0, change)], worker=WORKER)
        assert totals.wrong == 1 and totals.exact == 0
    assert summarize([ASK], [receipt(ASK, 0)], worker=WORKER).missed == 1


def test_failures_stay_in_the_denominator_and_never_count_as_refusals():
    r = receipt(REFUSE, 0)
    failed = {k: r[k] for k in ("index", "run", "digest")} | {"failure": "timeout"}
    totals = summarize([REFUSE], [failed], worker=WORKER)
    assert totals.p95_ms is totals.median_ms is None
    assert (totals.requests, totals.errors, totals.stopped, totals.should_stop) == (1, 1, 0, 1)
    with pytest.raises(ValueError, match="invalid_failure"):
        summarize([REFUSE], [failed | {"failure": False}], worker=WORKER)


def test_no_stale_mixed_or_duplicate_receipts():
    first, second = receipt(ASK, 0, ASK.expected), receipt(REFUSE, 1)
    for rows in (
        [first],
        [first, first],
        [second, second],
        [first, second | {"digest": first["digest"]}],
        [first, second | {"run": "f" * 64}],
        [first, second | {"index": True}],
        [first | {"client": "declined"}, second],
        [first, second | {"client": "opinion"}],
        [first | {"ms": True}, second],
        [first, second | {"trip": -1}],
        [first | {"ms": 15001}, second],
        [first, second | {"failure": "unknown"}],
        [first, second | {"evidence": {"source": "independent_pair", "reason": "error"}}],
    ):
        with pytest.raises(ValueError):
            summarize([ASK, REFUSE], rows, worker=WORKER)
    with pytest.raises(ValueError, match="duplicate_input"):
        summarize([ASK, ASK], [first, first], worker=WORKER)


@pytest.mark.parametrize(
    "bad",
    [
        {"台灯": ON},
        {"台灯": LEVEL, "壁灯": LEVEL},
        {"台灯": KEEP, "壁灯": KEEP},
        {"台灯": dict(op="bright", value=True), "壁灯": OFF},
        {"台灯": ON, "吊灯": KEEP},
        {"台灯": dict(op="off", value=50), "壁灯": OFF},
    ],
)
def test_incomplete_expected_or_returned_goal_is_a_broken_fixture(bad):
    with pytest.raises(ValueError):
        summarize([Case(ASK.text, bad)], [receipt(ASK, 0)], worker=WORKER)
    with pytest.raises(ValueError):
        summarize([ASK], [receipt(ASK, 0, bad)], worker=WORKER)


def test_equal_totals_can_hide_both_losses_and_gains():
    cases = [Case(ASK.text + suffix, ASK.expected) for suffix in ("", "！", "吧", "谢谢", "。")]
    before = [
        receipt(c, i, ASK.expected if i != 4 else None, ms)
        for i, (c, ms) in enumerate(zip(cases, [100, 300, 600, 500, 200]))
    ]
    after = [
        receipt(c, i, ASK.expected if i != 3 else None, ms) | {"run": OTHER}
        for i, (c, ms) in enumerate(zip(cases, [350, 310, 605, 10, 900]))
    ]
    result = compare(cases, reversed(before), iter(after), before_worker=WORKER, after_worker=OTHER)
    assert result.before.exact == result.after.exact == 4
    assert (result.retained_exact, result.lost_exact, result.gained_exact) == (3, 1, 1)
    assert result.retained_median_delta_ms == 10
    assert ASK.text not in repr(result) and "台灯" not in repr(result)


def test_new_wrong_goals_unwanted_actions_and_uncertain_labels_are_distinct():
    pair = {"台灯": ON, "壁灯": KEEP}
    cases = [ASK, REFUSE, OLDER]
    before = [receipt(c, i) for i, c in enumerate(cases)]
    after = [receipt(c, i, pair) | {"run": OTHER} for i, c in enumerate(cases)]
    result = compare(cases, before, after, before_worker=WORKER, after_worker=OTHER)
    assert (result.new_wrong, result.new_unwanted, result.new_unresolved) == (1, 1, 1)
    assert result.retained_median_delta_ms is None
    with pytest.raises(ValueError, match="mismatched_receipt"):
        compare(cases, before, after, before_worker=OTHER, after_worker=WORKER)
    with pytest.raises(ValueError, match="missing_receipts"):
        compare(cases, before, after[1:], before_worker=WORKER, after_worker=OTHER)


def test_missing_answer_due_to_failure_loses_a_success_without_timing_it():
    before = receipt(ASK, 0, ASK.expected)
    failure = dict(index=0, run=OTHER, digest=before["digest"], failure="timeout")
    change = compare([ASK], [before], [failure], before_worker=WORKER, after_worker=OTHER)
    assert change.lost_exact == change.after.errors == 1
    assert change.retained_median_delta_ms is None and change.after.missed == 0
