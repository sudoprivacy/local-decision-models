import pytest
from compare_lamp_prefix_vote import compare_cached_vote, cut_for_probe, paired_summary


def test_probe_keeps_earlier_aligned_chunks():
    for n in range(640, 2049):
        cut = cut_for_probe(n)
        assert cut % 64 == 0 and n - 296 < cut <= n - 232
        if ((n - 224) // 64) * 64 <= n - 232:
            assert cut == ((n - 224) // 64) * 64
    assert cut_for_probe(639) == cut_for_probe(2049) == 0
    assert [cut_for_probe(n) for n in (1119, 1120, 1121, 1128)] == [832, 832, 832, 896]


@pytest.mark.parametrize("power,choice", [(False, "turn_on"), (True, "turn_off")])
def test_confident_change_does_not_repeat(power, choice):
    vote = dict(probabilities=[0.05, 0.95], latency_ms=100)
    assert compare_cached_vote(vote, ["read", choice], power, None) == (vote, False)


@pytest.mark.parametrize("power,choice,best", [
    (False, "turn_on", 0.949), (True, "turn_off", 0.5), (False, "turn_off", 1),
    (True, "turn_on", 1), (None, "turn_on", 1), (0, "turn_on", 1),
    (True, "unsupported", 1), (False, "keep", 1), (False, "brighten", 1),
])
def test_uncertain_or_other_recomputes_and_bills_both(power, choice, best):
    votes = [dict(probabilities=[1, 0], latency_ms=450)]
    value = dict(probabilities=[1 - best, best], latency_ms=135)
    result, repeated = compare_cached_vote(value, ["read", choice], power, votes.pop)
    assert not votes and repeated and result == dict(probabilities=[1, 0], latency_ms=585)


@pytest.mark.parametrize("scores", [[], [1], [float("nan"), 0], [1, -1], [0.8, 0.5]])
def test_damaged_vote_is_an_error(scores):
    with pytest.raises(ValueError):
        compare_cached_vote(dict(probabilities=scores), ["turn_on", "turn_off"], False, None)


def test_pairs_use_frame_and_index_and_keep_unknown_results_unlabelled():
    row = dict(f=0, i=1, g="test", digest="same", ok=True, ms=50, m=0)
    summary = paired_summary([
        {**row, "m": 1, "digest": "other", "ok": False, "ms": 30, "reuse": 832},
        {**row, "f": 1, "ok": None}, row,
        {**row, "m": 1, "f": 1, "ok": None, "ms": 60, "repeat": True},
    ])["test"]
    assert summary["cases"] == 2 and summary["labelled"] == 1
    assert summary["losses"] == summary["different"] == summary["reruns"] == 1
    assert summary["baseline"]["matched"] == 1 and summary["probe"]["matched"] == 0
    assert summary["probe"]["p95_ms"] == 60 and summary["saved_ms"] == 5


@pytest.mark.parametrize("override", [
    dict(m=0), dict(m=True), dict(m=2), dict(ms=-1), dict(ms=float("nan")),
    dict(digest=""), dict(ok=None), dict(ok=1), dict(i=9), dict(g="other"),
])
def test_rejects_incomplete_or_inconsistent_pairs(override):
    row = dict(f=0, i=1, g="test", digest="same", ok=True, ms=50, m=0)
    with pytest.raises(ValueError):
        paired_summary([row, {**row, "m": 1, **override}])
