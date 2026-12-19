import json

import pytest

from scripts.report_office_power_overlap import measure, summarize


def turn(on):
    return dict(open=on, submitted=True, state_verified=True, entry_ms=210, send=880, ack=900, observed=2270,
                dom=dict(painted=310, ackPaint=930, finalPaint=2400, off=not on, visible="visible",
                         visibleEnd="visible", cleared=True, failed=False),
                metrics=dict(before_room_read=40, room_read_to_decision_ms=490, room_read=80,
                             scene_catalog_inference_ms=90, room_model_inference_ms=540,
                             scene_catalog=115, room_model=470, early_overlap_ms=110, early_join_ms=5),
                trace=[[800, 20], [865, 40], [900, 0], [930, 30], [1950, 50], [2270, 40]],
                sample=dict(samples=3, gap=25, links=dict(model_link_ssh=3, control_private=1)))


def pair():
    return dict(records=[turn(True), turn(False)], phase="done", restored=True, closed=True,
                hardware_writes=2, traffic=dict(http=11, ws=2, off_host=0))


def test_overlapping_inference_and_readback_are_not_double_counted():
    report = summarize([pair()])
    m = report["median_ms"]
    assert m["inference"] == 540 and m["decision_wait"] == 490
    assert sum(m[k] for k in ("to_plugin", "setup", "decision_wait", "decision_to_send", "write_rtt",
                              "ack_to_readback", "readback_to_paint")) == m["final"] == 2400
    assert m["enter_to_ack"] == 900 and m["ack_to_banner"] == 30
    assert m["gap_before_final"] == 280 and m["observation_window"] == 370
    assert m["without_final_window"] == 2030 and report["prior_poll_started_after_1s"] == 2
    assert report["prior_poll_started_after_2s"] == 0


def test_first_read_after_ack_and_no_network_coverage():
    b = pair()
    del b["traffic"]
    for r in b["records"]:
        del r["sample"]
        r["trace"] = r["trace"][:4]
        r["observed"] = 930
        r["dom"]["finalPaint"] = 1010
    report = summarize([b])
    assert report["median_ms"]["observation_window"] == 30
    assert report["subsecond_without_final_window"] == 2
    assert report["services"]["unobserved"] == 2 and report["network"]["max_gap_ms"] is None


def test_off_host_and_unknown_services_are_counted_without_publishing_details():
    b = pair()
    b["traffic"]["off_host"] = 1
    b["records"][0]["sample"]["links"]["web_opaque-address"] = 1
    b["records"][0]["text"] = "sensitive message"
    result = summarize([b])
    assert result["network"]["browser_off_host"] == result["services"]["unexpected"] == 1
    assert result["services"]["web_non_loopback"] == 1
    assert result["network"]["link_local_model_ssh"] == 6
    assert "opaque-address" not in json.dumps(result) and "sensitive" not in json.dumps(result)


@pytest.mark.parametrize("key,value", [("phase", "ready"), ("closed", False), ("restored", False),
                                       ("hardware_writes", 1), ("records", [turn(False), turn(True)])])
def test_requires_complete_restored_pair(key, value):
    with pytest.raises(ValueError):
        summarize([{**pair(), key: value}])


@pytest.mark.parametrize("key,value", [("state_verified", False), ("ack", 870), ("observed", 2260),
                                       ("send", 739), ("no_anchor", True), ("sent", True),
                                       ("trace", [[800, 20], [865, 40], [900, 0], [2270, 1500]])])
def test_reject_broken_evidence(key, value):
    with pytest.raises(ValueError):
        measure({**turn(True), key: value})


def test_do_not_confuse_a_banner_with_confirmed_power():
    row = turn(True)
    row["dom"]["off"] = True
    with pytest.raises(ValueError):
        measure(row)
