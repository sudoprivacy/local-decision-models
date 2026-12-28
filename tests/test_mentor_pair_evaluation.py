import hashlib

import pytest

from ldm.mentor.pair_evaluation import Case, summarize

WORKER = "e" * 64
ON = dict(op="on", value=None)
OFF = dict(op="off", value=None)
KEEP = dict(op="preserve", value=None)
LEVEL = dict(op="bright", value=45)
ASK = Case("台灯亮度到45%，壁灯关闭", {"台灯": LEVEL, "壁灯": OFF})
REFUSE = Case("举例说明打开台灯关闭壁灯", "stop")
OLDER = Case("壁灯保持，台灯开", "no_dual_power")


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
