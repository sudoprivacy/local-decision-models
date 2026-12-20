import json

import pytest

from scripts.report_paired_room_scoring import summarize


def inputs():
    rows = []
    for i, (before, after) in enumerate([(2, 90), (1, 55), (100, 110), (500, 115), (201, 100)]):
        for mode in (i % 2, 1 - i % 2):
            call = dict(step="member_votes", n=1, votes=[[0.7, 0.3]], ms=1.0, m=mode)
            rows.append(dict(i=i, m=mode, elapsed=after if mode else before, ok=True, g="private category",
                             content=[{"action": "delegate"}, {"label": "private target"}], calls=[call]))
    return rows


def test_pairs_are_aligned_by_mode_and_warmups_excluded():
    report = summarize(inputs(), expected_pairs=3)
    assert report["elapsed"] == dict(pairs=3, faster=2, baseline_ms=201, candidate_ms=110, saved_ms=101)
    assert report["baseline_first"]["pairs"] == 2 and report["candidate_first"]["saved_ms"] == 385
    assert report["member_steps"]["pairs"] == 3
    assert "private" not in json.dumps(report)
    assert report["identical_decisions"] == report["identical_scores"] == 3


def test_equal_totals_cannot_hide_regressions_or_vote_differences():
    rows = inputs()
    rows[5]["ok"] = rows[7]["ok"] = False
    rows[5]["content"][1]["label"] = "private alternative"
    rows[6]["content"][0]["action"] = "unknown"
    rows[5]["calls"][0]["votes"] = [[0.69, 0.31]]
    rows[6]["calls"][0]["step"] = "initial_purpose"
    report = summarize(rows, expected_pairs=3)
    assert report["baseline_correct"] == report["candidate_correct"] == 2
    assert report["regressions"] == report["improvements"] == 1
    assert report["identical_decisions"] == report["identical_scores"] == 1
    assert report["changed_call_layout"] == 1
    assert report["member_steps"]["pairs"] == 2
    assert "private" not in json.dumps(report)


@pytest.mark.parametrize("mutation", [
    lambda rows: rows.pop(),
    lambda rows: rows.__delitem__(slice(-2, None)),
    lambda rows: rows[1].update(m=0),
    lambda rows: rows[2].update(i=3),
    lambda rows: rows[6].update(g="another"),
    lambda rows: rows[4].update(ok=1),
    lambda rows: rows[4].update(elapsed=float("nan")),
    lambda rows: rows[4].update(content=[{}, {}]),
    lambda rows: rows[5].update(calls=[]),
    lambda rows: rows[5]["calls"][0].update(m=0),
    lambda rows: rows[5]["calls"][0].update(ms=-1),
    lambda rows: rows[5]["calls"][0].update(n=True),
    lambda rows: rows[5]["calls"][0].update(votes=[]),
    lambda rows: rows[5]["calls"][0].update(votes=[[1.1]]),
])
def test_reject_partial_or_corrupt_runs_including_warmup(mutation):
    rows = inputs()
    mutation(rows)
    with pytest.raises(ValueError):
        summarize(rows, expected_pairs=3)
