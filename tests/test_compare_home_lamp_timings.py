from copy import deepcopy

import pytest

from scripts.compare_home_lamp_timings import report


def trials():
    fixtures = ["prior"] * 2 + ["on"] * 40 + ["prior"] * 3 + ["negative"] * 3 + ["off"] * 8 + ["keep"] * 4
    for i, group in enumerate(fixtures):
        slow = group == "on" and i % 4 == 0
        for arm in (1, 0):
            yield dict(i=i, g=group, m=arm, elapsed=(900 if slow else 500) - arm,
                       joint=not slow, ok=not slow, content=[{"prompt": "private"}, {"choice": i}],
                       scores=["a", "b"])


def test_include_misses_and_exclude_unrelated_fast_path_rows():
    summary = report(trials())
    assert summary["all_named"]["pairs"] == 55
    assert summary["on"]["correct"] == [30, 30]
    assert summary["on"]["p90_ms"] == [900, 899]
    assert summary["on_missed"]["pairs"] == 10
    assert summary["on_correct"]["paired_saving_ms"] == 1
    assert summary["prior"]["faster"] == 3
    assert "private" not in str(summary)


@pytest.mark.parametrize("failure", ["missing", "subset", "warm", "duplicate", "order", "choice", "label", "cohort",
                                     "nan", "empty", "nonboolean"])
def test_reject_inconsistent_or_incomplete_runs(failure):
    rows = list(trials())
    if failure == "missing":
        rows.pop()
    elif failure == "subset":
        rows = [r for r in rows if r["joint"]]
    elif failure == "warm":
        rows = rows[2:]
    elif failure == "duplicate":
        rows.append(deepcopy(rows[-1]))
    elif failure == "order":
        rows[0]["scores"].reverse()
    elif failure == "choice":
        rows[3]["content"][1]["choice"] = 99
    elif failure == "label":
        rows[4]["ok"] = not rows[4]["ok"]
    elif failure == "cohort":
        rows[-1]["g"] = "on"
    elif failure == "nan":
        rows[4]["elapsed"] = float("nan")
    elif failure == "empty":
        rows[7]["scores"] = []
    elif failure == "nonboolean":
        rows[6]["ok"] = 1
    with pytest.raises(ValueError):
        report(rows)
