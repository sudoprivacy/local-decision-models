from copy import deepcopy

import pytest

from audit_spoken_power import summarize, voice_cases


def records():
    for index, (kind, _, goal, n) in enumerate(voice_cases("地灯", "壁灯", "条灯", "条灯1")):
        for arm in [index % 2 == 0, index % 2 != 0]:
            yield dict(i=index, kind=kind, goal=goal, mode=arm, executed=False, exact=True, n=n,
                       op=goal if n else "hold", write=bool(n), ms=750.0)


def test_all_cases_are_unique_and_indexed_by_arm():
    items = list(voice_cases("地灯", "壁灯", "条灯", "条灯1"))
    assert len(items) == len({text for _, text, _, _ in items}) == 46
    rows = list(records())
    report = summarize(reversed(rows))
    assert report["original"] == report["candidate"]
    assert report["original"]["power"]["verdicts"] == {"exact": 22}
    assert report["original"]["non_immediate"]["verdicts"] == {"withheld": 24}
    assert report["original"]["power"]["median_ms"] == 750


def test_negative_commands_and_incomplete_responses_are_counted_separately():
    rows = list(records())
    for r in rows:
        if r["mode"]:
            if r["i"] == 0:
                r.update(exact=False, n=4, op="turn_off", write=True)
            if r["i"] == 12:
                r.update(exact=False, n=0, op="clarify", write=False)
            if r["i"] == 15:
                # Correct direction and count, wrong device IDs.
                r.update(exact=False)
    result = summarize(rows)
    assert result["transitions"]["stay"]["withheld -> wrong"] == 1
    assert result["candidate"]["power"]["verdicts"] == {"exact": 20, "wrong": 1, "unresolved": 1}


@pytest.mark.parametrize("change", [
    {"executed": True}, {"executed": 0}, {"i": -1}, {"i": True}, {"ms": float("nan")}, {"ms": 0},
    {"n": 1}, {"write": False}, {"op": "turn_off"}, {"goal": "stay"}, {"mode": 1}, {"kind": "both"},
])
def test_refuse_inconsistent_comparisons(change):
    rows = list(records())
    rows[24].update(change)
    with pytest.raises(ValueError):
        summarize(rows)


def test_require_every_sample_in_both_orders():
    rows = list(records())
    with pytest.raises(ValueError, match="Incomplete"):
        summarize(rows[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        summarize(rows + [deepcopy(rows[0])])
