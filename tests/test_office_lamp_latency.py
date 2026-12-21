from copy import deepcopy

import pytest
from office_lamp_latency import summarize


def pair():
    row = dict(submitted=True, state_verified=True, signed_baseline=True, ordered_stream=True,
               correlated_id=True, confirmed_saved=True, clock=1000, open=True, fresh_ms=25, send=790,
               ack=805, observed=2000, trace=[[735, 0], [770, 25], [805, 0], [2000, 20]],
               dom={"finalPaint": 2200}, metrics={"control_to_ack": 100, "room_model": 302, "scene_catalog": 167})
    return dict(hardware_writes=2, restored=True, traffic={"off_host": 0},
                records=[row, dict(deepcopy(row), open=False, clock=4000)])


def test_separate_command_and_readback_and_avoid_averaging_performance_claims():
    data = pair()
    row = data["records"][1]
    row["trace"][2][0] = row["ack"] = 825
    row["extra"] = "private material"
    report = summarize([data])
    assert report["count"] == 2 and report["ack_under"] == 0
    assert report["extra_under_if_last_read_free"] == 1 and report["fastest_adjusted_miss_ms"] == 800
    assert report["timings"]["ack"] == {"median_ms": 815, "p90_ms": 825}
    assert report["timings"]["ack_to_observation"]["median_ms"] == 1185
    assert report["timings"]["observation_to_display"]["median_ms"] == 200
    assert report["timings"]["model_calls"]["median_ms"] == 469
    assert "private material" not in str(report)
    assert summarize([data], 900)["fastest_adjusted_miss_ms"] is None


@pytest.mark.parametrize("key,value", [
    ("open", False), ("signed_baseline", False), ("state_verified", 1), ("submitted", False),
    ("ordered_stream", False), ("correlated_id", False), ("confirmed_saved", False), ("fresh_ms", 5),
    ("ack", 802), ("send", 760), ("observed", 2100), ("dom", {"finalPaint": 900}),
    ("clock", 4000), ("fresh_ms", True), ("trace", []),
])
def test_invalid_record_rejects_whole_pair(key, value):
    data = pair()
    data["records"][0][key] = value
    with pytest.raises(ValueError):
        summarize([data])


@pytest.mark.parametrize("key,value", [
    ("traffic", {"off_host": 1}), ("restored", False), ("hardware_writes", 0), ("records", []),
])
def test_avoid_including_controller_only_or_remote_runs(key, value):
    with pytest.raises(ValueError):
        summarize([{**pair(), key: value}])


def test_no_partial_empty_or_duplicate_reports():
    with pytest.raises(ValueError):
        summarize([])
    with pytest.raises(ValueError):
        summarize([pair(), pair()])
    with pytest.raises(ValueError):
        summarize([pair()], 0)
