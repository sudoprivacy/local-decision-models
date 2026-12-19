import json
import sys

import pytest

from scripts.report_office_turn_latency import main, segments, summarize


def query():
    return dict(entry_ms=250, sent=True, dom=dict(finalPaint=1050, failed=False),
                metrics=dict(before_room_read=20, room_read_to_decision_ms=710,
                             room_model_inference_ms=660, scene_catalog_inference_ms=100,
                             room_read=80, scene_catalog=130))


def power():
    row = query()
    row.pop("sent")
    row.update(submitted=True, state_verified=True, send=1210, ack=1226, observed=3400)
    row["dom"]["finalPaint"] = 3500
    return row


def capture(*rows, writes=0):
    return dict(records=list(rows), hardware_writes=writes, phase="done", closed=True, restored=True)


def test_distinguish_model_wait_ack_and_readback_without_double_counting():
    result = summarize([capture(query()), capture(power(), writes=1)])
    read = result["query"]
    assert read["median_ms"] == dict(to_plugin=250, plugin_setup=20, model=660, decision_residual=50,
                                     decision_to_render=70)
    assert read["enter_to_render_median_ms"] == 1050
    write = result["lamp_power"]
    assert write["enter_to_ack_median_ms"] == 1226
    assert write["median_ms"]["decision_to_send"] == 230
    assert write["median_ms"]["write_rtt"] == 16
    assert write["median_ms"]["ack_to_observation"] == 2174
    assert write["enter_to_render_median_ms"] == 3500
    assert write["ack_under_1s"] == 0


def test_total_is_per_turn_not_sum_of_stage_medians():
    a, b, c = query(), query(), query()
    a["entry_ms"] += 100
    b["metrics"]["before_room_read"] += 100
    for row in (a, b, c):
        row["dom"]["finalPaint"] += 100
    result = summarize([capture(a, b, c)])["query"]
    assert sum(result["median_ms"].values()) == 1050
    assert result["enter_to_render_median_ms"] == 1150


def test_show_missing_progress_separately_from_slow_or_completed_turns():
    a, b, c = power(), power(), power()
    a["dom"].update(painted=950, ackPaint=1300)
    b["dom"].update(painted=1000, ackPaint=1320)
    result = summarize([capture(a, b, c, writes=3), capture(query())])
    assert result["lamp_power"]["progress_count"] == 2
    assert result["lamp_power"]["progress_under_1s"] == 1
    assert result["lamp_power"]["enter_to_progress_median_ms"] == 975
    assert result["lamp_power"]["ack_progress_count"] == 2
    assert result["lamp_power"]["enter_to_ack_progress_median_ms"] == 1310
    assert result["query"]["enter_to_progress_median_ms"] is None
    a["dom"]["ackPaint"] = 1210
    with pytest.raises(ValueError, match="acknowledgement"):
        summarize([capture(a, writes=1)])


@pytest.mark.parametrize("change", [
    {"no_anchor": True}, {"observed": 1175}, {"send": 979}, {"ack": False}, {"ack": 1209},
    {"state_verified": False}, {"dom": {"failed": True}}, {"entry_ms": -3}, {"entry_ms": 4.5},
])
def test_reject_bad_timings(change):
    with pytest.raises(ValueError):
        segments({**power(), **change}, power=True)


def test_incomplete_or_misclassified_writes_are_never_counted_as_queries():
    for item in [capture(power()), capture(), capture(power(), writes=2),
                 {**capture(query()), "closed": False}, {**capture(power(), writes=1), "restored": False}]:
        with pytest.raises(ValueError):
            summarize([item])


def test_private_fields_and_file_names_do_not_reach_report(tmp_path, monkeypatch, capsys):
    path = tmp_path / "hidden.json"
    path.write_text(json.dumps(capture({**query(), "text": "hidden", "trace": ["hidden"]})))
    monkeypatch.setattr(sys, "argv", ["report", str(path)])
    main()
    out = capsys.readouterr()
    assert "hidden" not in out.out + out.err
    assert json.loads(out.out)["query"]["count"] == 1
    path.write_text('{"hidden": true}')
    with pytest.raises(SystemExit):
        main()
    out = capsys.readouterr()
    assert "hidden" not in out.out + out.err
