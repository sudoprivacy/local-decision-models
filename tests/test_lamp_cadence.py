import json
import sys

import pytest

from scripts.report_lamp_cadence import main, summarize


def test_uses_full_round_trips_and_only_adjacent_eligible_trials():
    result = summarize([
        [0, 1, [[1100, 100], [1300, 50]]],
        [2200, 0, [[1100, 100], [1300, 50]]],
        [4400, 0, [[900, 25]]],
        [19400, 1, [[1150, 50]]],
    ])
    assert result["on"] == {
        "trials": 2, "matched_before_1s": 0, "stale_read_started_at_or_after_1s": 1,
        "median_first_match_ms": 1225, "median_window_ms": 725,
        "with_stale_read": 1, "median_between_requests_ms": 150,
    }
    assert result["off"]["matched_before_1s"] == 1
    assert result["adjacent_opposite"]["pairs"] == 1
    assert result["adjacent_opposite"]["compatible"] == 1


@pytest.mark.parametrize("delta,strict,tolerant", [
    (600, 0, 0), (1800, 0, 1), (1899, 0, 1), (1900, 1, 1),
    (2100, 1, 1), (2101, 0, 1), (2200, 0, 1), (2201, 0, 0), (6000, 1, 1),
])
def test_nonzero_multiples_and_inclusive_edges(delta, strict, tolerant):
    polls = [[130, 30], [200, 10]]
    result = summarize([[0, 1, polls], [delta, 0, polls]])["adjacent_opposite"]
    assert result["compatible"] == strict
    assert result["compatible_with_tolerance"] == tolerant


def test_first_read_is_not_counted_as_a_stale_poll():
    result = summarize([[0, 1, [[1200, 20]]]])
    assert result["on"]["stale_read_started_at_or_after_1s"] == 0
    assert result["on"]["median_between_requests_ms"] is None
    assert result["off"]["median_first_match_ms"] is None


def test_rounding_slack_cannot_make_negative_gaps():
    actual = summarize([[0, 0, [[10, 11], [20, 12]]]])["all"]
    assert actual["median_between_requests_ms"] == 0
    assert actual["median_window_ms"] == 20


@pytest.mark.parametrize("series", [
    [], None, [None], [[0, 1]], [[0, True, [[20, 2]]]], [[0, 2, [[20, 2]]]],
    [[-1, 0, [[20, 2]]]], [[0, 1, []]], [[0, 1, [[1, 4]]]], [[0, 1, [[1, False]]]],
    [[0, 1, [[10, 2], [11, 4]]]], [[20, 0, [[20, 1]]], [39, 1, [[20, 1]]]],
])
def test_reject_bad_input(series):
    with pytest.raises(ValueError):
        summarize(series)


def test_cli_only_emits_aggregate(tmp_path, monkeypatch, capsys):
    path = tmp_path / "private.json"
    path.write_text(json.dumps({"series": [[0, 1, [[25, 10]]]], "extra": "private"}))
    monkeypatch.setattr(sys, "argv", ["report", str(path)])
    main()
    captured = capsys.readouterr()
    assert "private" not in captured.out
    assert set(json.loads(captured.out)) == {"all", "on", "off", "adjacent_opposite"}
    path.write_text('{"private":0}')
    with pytest.raises(SystemExit):
        main()
    assert "private" not in capsys.readouterr().err
