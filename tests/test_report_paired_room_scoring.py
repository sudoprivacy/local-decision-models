import json

import pytest

from scripts.report_paired_room_scoring import summarize, summarize_layer_replay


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


def layer_inputs():
    rows = inputs()
    for r in rows:
        if r["m"]:
            r["calls"][0]["comparison"] = {"separate": [30, 0, 0], "joined": [20, 0, 0]}
    return rows


def test_replays_never_use_outer_request_time_or_mask_hidden_state_drift():
    rows = layer_inputs()
    rows[1]["calls"][0]["comparison"]["separate"] = [900, 99, 1]
    rows[5]["calls"][0]["comparison"]["joined"] = [36, 123, 4]
    rows[6]["calls"][0]["comparison"]["separate"] = [32, 9, 1]
    report = summarize_layer_replay(rows, expected_pairs=3)
    assert report["scope"] == "isolated_layer_replay"
    assert report["elapsed"] == dict(pairs=3, faster=2, baseline_ms=30, candidate_ms=20, saved_ms=10)
    assert report["separate_first"]["pairs"] == 2 and report["joined_first"]["saved_ms"] == 12
    assert report["joined_changed"] == report["separate_changed"] == 1
    assert report["affected_layer_outputs"] == [1, 4]
    assert report["different_elements"] == [9, 123]
    assert report["original_equal_decisions"] == report["original_equal_scores"] == 3
    assert "private" not in json.dumps(report)


@pytest.mark.parametrize("step", ["choose_direction", "named_open_votes"])
def test_joint_vote_is_compared_with_both_baseline_calls(step):
    rows = inputs()
    for r in rows:
        member = r["calls"][0]
        member.update(ms=275 if r["m"] else 200)
        r["calls"].append(dict(member, step=step, ms=0 if r["m"] else 115, used=bool(r["m"])))
    # The last invocation paid for polarity but ended without using it.
    for r in rows[-2:]:
        r["calls"].pop()
        r["calls"][0].update(joint=bool(r["m"]))
    report = summarize(rows, expected_pairs=3)
    assert report["member_steps"] == {"pairs": 0}
    assert report["scope_and_direction_steps"] == dict(pairs=3, faster=2, baseline_ms=315,
                                                       candidate_ms=275, saved_ms=40)


@pytest.mark.parametrize("bad", [None, {}, [1], [True, 0, 0], [0, 0, 0], [1, 1, 0], [1, 0, 1],
                                 [1, 65, 65], [1, -1, 0], [1, 2, 3], [1, False, 0]])
def test_invalid_layer_comparison_even_at_warmup(bad):
    rows = layer_inputs()
    rows[1]["calls"][0]["comparison"]["joined"] = bad
    with pytest.raises(ValueError):
        summarize_layer_replay(rows, expected_pairs=3)


@pytest.mark.parametrize("idx", [0, 1, 6])
def test_replay_must_be_present_only_once_on_candidate(idx):
    rows = layer_inputs()
    if idx == 0:
        rows[0]["calls"][0]["comparison"] = {}
    elif idx == 1:
        rows[1]["calls"][0].pop("comparison")
    else:
        rows[6]["calls"].append(rows[6]["calls"][0].copy())
    with pytest.raises(ValueError):
        summarize_layer_replay(rows, expected_pairs=3)
