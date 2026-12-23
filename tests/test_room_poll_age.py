import json
import sys

import pytest

from scripts.report_room_poll_age import main, summarize


def example():
    return dict(devices=13, interval_ms=500, window_ms=1000, hardware_writes=0, stable=True,
                records=[[0, 0, 125_000], [1, 500_000, 750_000]])


def test_elapsed_coverage_includes_cold_start_and_never_counts_pending_read():
    result = summarize(example())
    assert result["time_covered_pct_by_request_age_ms"] == {
        "100": 0, "250": 12.5, "500": 62.5, "1000": 87.5,
    }
    assert result["no_sample_ms"] == 125
    assert result["request_to_ready_ms"] == {"median": 187.5, "max": 250}


def test_skipped_slots_do_not_freeze_age_and_pending_last_poll_does_not_replace_previous():
    sample = example()
    sample.update(window_ms=2000, records=[[0, 0, 50_000], [3, 1_505_000, 2_001_000]])
    r = summarize(sample, (500, 2000))
    assert r["completed_inside"] == 1 and r["missed_slots"] == 2
    assert r["time_covered_pct_by_request_age_ms"] == {"500": 22.5, "2000": 97.5}


def test_result_exactly_at_cutoff_does_not_supply_earlier_messages():
    sample = example()
    sample.update(records=[[1, 500_000, 1_000_000]])
    r = summarize(sample, (500,))
    assert r["completed_inside"] == 0 and r["no_sample_ms"] == 1000
    assert r["time_covered_pct_by_request_age_ms"] == {"500": 0}


@pytest.mark.parametrize("change", [
    {"stable": 1}, {"stable": False}, {"hardware_writes": 1}, {"hardware_writes": False},
    {"devices": 0}, {"interval_ms": -1}, {"window_ms": 990}, {"records": []},
    {"records": [[0, 1]]}, {"records": [[0, False, 2]]}, {"records": [[0, 2, 1]]},
    {"records": [[1, 0, 34]]}, {"records": [[0, 500_000, 600_000]]},
    {"records": [[0, 0, 10], [0, 11, 50]]}, {"records": [[2, 1_000_000, 1_001_000]]},
    {"records": [[0, 0, 550_000], [1, 500_000, 750_000]]},
])
def test_refuse_invalid_capture(change):
    with pytest.raises(ValueError):
        summarize({**example(), **change})


def test_cli_output_omits_unrelated_data(tmp_path, capsys, monkeypatch):
    path = tmp_path / "private.json"
    path.write_text(json.dumps({**example(), "message": "must stay private"}))
    monkeypatch.setattr(sys, "argv", ["report", str(path)])
    main()
    out = capsys.readouterr().out
    assert json.loads(out)["reads"] == 2
    assert "private" not in out and "records" not in out
