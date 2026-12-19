import json
import sqlite3
from contextlib import closing

import pytest

from scripts.report_office_lamp_latency import report, summarize


def trace(initial=False, change_at=1800):
    def read(t, power):
        return dict(event="read", power=power, elapsed_ms=t, read_ms=20)

    rows = [
        read(30, initial), read(80, initial),
        dict(event="write_reply", ack=True, elapsed_ms=120, exchange_ms=17),
        read(150, initial), read(1120, initial),
    ]
    if change_at is not None:
        rows.extend([read(120 + change_at, not initial), read(4120, initial)])
    return rows


def test_measure_first_change_in_either_direction_without_assuming_ack_is_success():
    data = summarize(json.dumps(trace(power, t)) for power, t in [(False, 1500), (True, 2100), (False, None)])
    assert data["acknowledged"] == 3
    assert data["no_power_change_observed"] == 1
    assert data["ack_to_first_changed_read_ms"] == {"n": 2, "median": 1800, "p90": 2100}
    assert data["field_start_to_send_ms"]["median"] == 103
    assert data["gateway_exchange_ms"]["median"] == 17
    assert data["reads_to_change"]["median"] == 3
    assert data["last_old_or_ack_to_changed_read_ms"]["median"] == 800
    assert data["old_power_still_returned_at_or_after_ms"] == {
        "500": 3, "1000": 3, "2000": 0, "3000": 0, "4000": 0,
    }


def test_late_reply_is_not_necessarily_a_late_poll():
    late_start = trace(True)
    late_start[4]["elapsed_ms"] += 20
    # Count the old state just before the first change, never the later reversal.
    data = summarize(map(json.dumps, (trace(), late_start, trace(change_at=None))))
    assert data["old_power_still_returned_at_or_after_ms"]["1000"] == 3
    assert data["old_power_read_started_at_or_after_ms"]["1000"] == 1
    assert data["ack_to_last_old_read_start_ms"] == {"n": 3, "median": 980, "p90": 1000}
    assert data["last_old_read_start_to_first_change_reply_ms"] == {"n": 2, "median": 810, "p90": 820}


def test_no_old_read_does_not_invent_a_poll_at_ack():
    rows = trace()
    data = summarize(map(json.dumps, (rows[:3], rows[:3] + rows[5:])))
    assert data["acknowledged"] == 2
    assert data["ack_to_last_old_read_start_ms"] is None
    assert data["last_old_read_start_to_first_change_reply_ms"] is None
    assert not any(data["old_power_read_started_at_or_after_ms"].values())


def test_missing_readback_and_invalid_events_are_counted_separately():
    broken = ["{", "null", "[]"]
    for i, patch in [
        (2, {"ack": 1}), (2, {"ack": False}), (2, {"event": "read"}), (2, {"exchange_ms": 63}),
        (1, {"power": True}), (3, {"power": 1}), (3, {"elapsed_ms": 119}), (4, {"read_ms": -1}),
    ]:
        rows = trace()
        rows[i].update(patch)
        broken.append(json.dumps(rows))
    data = summarize([*broken, json.dumps(trace()[:3])])
    assert data["excluded"] == len(broken)
    assert data["acknowledged"] == data["no_power_change_observed"] == 1
    assert data["ack_to_first_changed_read_ms"] is None
    assert data["post_ack_read_ms"] is None
    assert data["initial_read_ms"]["n"] == 1
    assert data["pre_send_recheck_ms"]["n"] == 1


def test_read_costs_exclude_polling_delay_and_count_inclusive_thresholds():
    slow = trace()
    for row in slow:
        row["elapsed_ms"] += 1000
    slow[0]["read_ms"] = 1019
    slow[4]["read_ms"] = 500
    slow[6]["read_ms"] = 1000
    data = summarize(map(json.dumps, (trace(change_at=None), slow)))
    assert data["initial_read_ms"] == {
        "n": 2, "median": 519.5, "p90": 1019, "max": 1019, "at_least_500_ms": 1, "at_least_1000_ms": 1,
    }
    assert data["pre_send_recheck_ms"]["max"] == 20
    assert data["post_ack_read_ms"] == {
        "n": 6, "median": 20, "p90": 1000, "max": 1000, "at_least_500_ms": 2, "at_least_1000_ms": 1,
    }
    assert data["ack_to_first_changed_read_ms"]["median"] == 1800


def test_read_only_report_filters_actions_and_omits_private_fields(tmp_path):
    path = tmp_path / "test ledger.sqlite"
    with pytest.raises(FileNotFoundError):
        report(path)
    assert not path.exists()
    rows = trace()
    rows[0]["private"] = "sensitive-message"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE field_readbacks(action, samples)")
        for action in ("apply", "restore", "set-power"):
            db.execute("INSERT INTO field_readbacks VALUES (?,?)", (action, json.dumps(rows)))
    original = path.read_bytes()
    data = report(path)
    assert data["acknowledged"] == 1
    assert "sensitive-message" not in json.dumps(data)
    assert original == path.read_bytes()
