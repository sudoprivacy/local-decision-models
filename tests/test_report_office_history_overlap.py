"""No live room, employee history or model access is needed to check the summary."""
import json

import pytest

from scripts.report_office_history_overlap import summarize


def _capture(width=3):
    rows = []
    for item in [0, 1, 2, 3, 3, 2, 1, 0, 1, 3, 0, 2] * (width - 1):
        case = []
        for mode, start in enumerate([72, 15, 3][:width]):
            prepared = start + 125
            row = dict(mode=mode, item=item, action=["turn_on", "turn_on", "read", "list_devices"][item],
                       match=True, ms=[70, start, start + 72, prepared, 500, prepared + 500],
                       calls=[[100, 119], [475, 495]], private="private_value")
            if width == 3:
                row["ready"] = [start + 2 if mode == 2 else 0, start + 1, start + 2]
            case.append(row)
        rows.append(case)
    return dict(complete=True, unchanged=True, hardware_writes=0, records=rows, seq="private_value")


@pytest.mark.parametrize("width", [2, 3])
def test_complete_summary_is_aggregate_only(width):
    result = summarize(_capture(width))
    assert "private_value" not in json.dumps(result)
    assert result["scope"] == "history_to_advice"
    assert result["cases"] == 12 * (width - 1)
    assert len(result["modes"]) == width
    assert result["modes"][0]["versus"] == {}
    assert result["modes"][1]["versus"][0] == dict(
        faster=result["cases"], median_saved_ms=57, worst_saved_ms=57)
    if width == 2:
        assert "restore_begin" not in result["modes"][0]["median_ms"]
    else:
        last = result["modes"][2]
        assert last["median_ms"] == dict(observation=75, preparation=128, scoring=500, decision=628,
                                         restore_begin=5, restore_work=65, last_submission=5)
        assert last["versus"][1]["median_saved_ms"] == 12
        assert last["versus"][0]["median_saved_ms"] == 69


def test_outliers_are_retained_and_comparisons_paired():
    data = _capture()
    for i, case in enumerate(data["records"]):
        for mode, delay in enumerate(((0, 0, 0), (150, 0, 150), (100, 0, 350))[i % 3]):
            case[mode]["ms"][4] += delay
            case[mode]["ms"][5] += delay
    result = summarize(data)["modes"]
    assert result[2]["slowest_decision_ms"] == 978
    assert result[2]["versus"][0] == dict(faster=16, median_saved_ms=69, worst_saved_ms=-181)
    assert result[0]["median_ms"]["decision"] - result[2]["median_ms"]["decision"] == 19
    assert result[2]["versus"][1]["median_saved_ms"] == -138


@pytest.mark.parametrize("flag", [
    dict(complete=False), dict(unchanged=False), dict(unchanged=1), dict(error="failed"),
    dict(hardware_writes=False), dict(hardware_writes=1), dict(records=[]),
])
def test_incomplete_or_changed_run_rejected(flag):
    with pytest.raises(ValueError):
        summarize({**_capture(), **flag})


@pytest.mark.parametrize("mutate", [
    lambda rows: rows.pop(),
    lambda rows: rows.reverse(),
    lambda rows: rows[0].pop(),
    lambda rows: rows[0].reverse(),
    lambda rows: rows[0][0].update(mode=False),
    lambda rows: rows[0][0].update(item=False),
    lambda rows: rows[0][1].update(item=1),
    lambda rows: rows[0][2].update(action="keep"),
    lambda rows: [r.update(action="turn_on") for r in rows[2]],
    lambda rows: rows[0][1].update(match=False),
    lambda rows: rows[0][0]["ms"].__setitem__(0, 73),
    lambda rows: rows[0][2]["ms"].__setitem__(2, 1),
    lambda rows: rows[0][1]["ms"].__setitem__(5, 641),
    lambda rows: rows[0][1]["ms"].__setitem__(1, float("inf")),
    lambda rows: rows[0][1]["ms"].__setitem__(3, float("nan")),
    lambda rows: rows[0][1]["calls"][0].__setitem__(1, 150),
    lambda rows: rows[0][2]["calls"][1].__setitem__(0, -1),
    lambda rows: rows[0][2].update(ready=[71, 4, 5]),
    lambda rows: rows[0][2].update(ready=[0, 100, 5]),
    lambda rows: rows[0][2].update(ready=[0, 4, 129]),
])
def test_reject_dropped_reordered_or_impossible_measurements(mutate):
    data = _capture()
    mutate(data["records"])
    with pytest.raises(ValueError):
        summarize(data)


def test_reject_mixed_timing_layouts():
    data = _capture(2)
    data["records"][0][1]["ready"] = [0, 16, 17]
    with pytest.raises(ValueError):
        summarize(data)
