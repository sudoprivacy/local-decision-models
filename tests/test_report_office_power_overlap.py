import json

import pytest

from scripts.report_office_power_milestones import summarize as milestones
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


def collection_pair():
    batch = pair()
    batch["records"][0]["clock"] = 10000
    batch["records"][1]["clock"] = 13000
    rows = [[at, at + 12, on, 35, 47] for at, on in [
        (9600, False), (10895, False), (11100, False), (12000, True), (12700, True),
        (13300, True), (13891, True), (15300, False), (15500, False)]]
    batch.update(listener_ready=True, listener_exit=0,
                 collection=dict(rows=rows, push=[[12400, True], [15000, False]], push_lux=[],
                                 unmatched=0, closed=False, duration=6000, complete=True))
    return batch


def test_independent_state_observers_compare_receipts_and_preserve_negative_leads():
    from scripts.report_office_collection_visibility import summarize as visibility

    batch = collection_pair()
    result = visibility(batch)
    assert result["samples"] == 9 and result["median_query_ms"] == 12
    assert result["response_targets"]["optical_change"]["measured"] == 0
    assert result["after_ack_ms"]["open"] == dict(stale_queries=1, last_stale_start_ms=200,
                                                   first_room_ms=1112, field_ms=1370, room_lead_ms=258,
                                                   first_push_ms=1500, push_lead_ms=-130)
    restore = result["after_ack_ms"]["restore"]
    assert restore["last_stale_start_ms"] is None and restore["stale_queries"] == 0
    assert restore["room_lead_ms"] == -42 and restore["push_lead_ms"] == 270
    batch["collection"]["push"] = []
    batch["collection"]["rows"][-1][-1] += 3
    batch["collection"]["push_lux"].append([15440, 0, 99])
    result = visibility(batch)
    assert result["sensor_changes"] == result["sensor_reports"] == 1
    assert result["after_ack_ms"]["restore"]["first_push_ms"] is None
    assert result["response_targets"]["optical_change"]["measured"] == 0
    assert "15440" not in json.dumps(result)


@pytest.mark.parametrize("path, value", [
    (("listener_ready",), False), (("listener_exit",), False), (("restored",), False),
    (("traffic", "off_host"), 1), (("records", 0, "clock"), True), (("records", 1, "clock"), 12000),
    (("collection", "complete"), False), (("collection", "unmatched"), 1),
    (("collection", "duration"), 200), (("collection", "closed"), True),
    (("collection", "timeout"), True), (("collection", "rows"), []),
    (("collection", "rows", 0, 2), True), (("collection", "rows", 1, 2), True),
    (("collection", "rows", 2, 0), 10901), (("collection", "rows", 3, 2), 1),
    (("collection", "rows", 4, 2), False), (("collection", "rows", 7, 3), float("nan")),
    (("collection", "rows", 8, 4), False), (("collection", "push", 1, 0), 13700),
    (("collection", "push", 0, 1), 1), (("collection", "push", 1, 0), 15524),
    (("collection", "push"), [[11400, True], [12100, False]]),
    (("collection", "push_lux"), [[12130, True, 1]]),
])
def test_incomplete_independent_observation_never_counts(path, value):
    from scripts.report_office_collection_visibility import summarize as visibility

    batch = collection_pair()
    obj = batch
    for key in path[:-1]:
        obj = obj[key]
    obj[path[-1]] = value
    with pytest.raises(ValueError):
        visibility(batch)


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


def test_readback_budget_keeps_earlier_stale_polls_and_last_two_durations():
    b = pair()
    b["records"][1]["dom"]["finalPaint"] += 200
    report = summarize([b])
    budget = report["readback_budget"]
    assert report["sampled_readback_budget"] == budget
    assert budget["median_polls"] == 3 and budget["first_read_changed"] == 0
    assert budget["total_ms"] == dict(before_prior_start=2000, prior_read=100, last_gap=560, changed_read=80)
    assert sum(budget["total_ms"].values()) == report["total_ms"]["ack_to_readback"]
    assert budget["zero_last_gap_median_final_ms"] == 2220
    assert budget["zero_window_median_final_ms"] == 2130
    assert budget["zero_window_subsecond"] == budget["zero_last_gap_subsecond"] == 0


def test_readback_budget_treats_first_hit_as_no_previous_poll():
    b = pair()
    for row, paint in zip(b["records"], [1010, 1009], strict=True):
        row["trace"][3:] = [[940, 30]]
        row["observed"] = 940
        row["dom"]["finalPaint"] = paint
    budget = summarize([b])["readback_budget"]
    assert budget["first_read_changed"] == 2
    assert budget["total_ms"] == dict(before_prior_start=0, prior_read=0, last_gap=20, changed_read=60)
    assert budget["zero_last_gap_subsecond"] == 1 and budget["zero_window_subsecond"] == 2


def test_elapsed_budget_keeps_render_and_excludes_parallel_calls():
    b = pair()
    b["records"][1]["dom"]["finalPaint"] = 2350
    result = summarize([b])
    budget = result["budget"]
    assert sum(budget["stage_totals_ms"].values()) == result["total_ms"]["final"] == 4750
    assert budget["stage_totals_ms"]["decision_wait"] == 980
    assert budget["stage_totals_ms"]["readback_to_paint"] == 210
    assert budget["readback_over_one_second"] == 2
    assert budget["instant_readback_estimate"] == dict(fastest_ms=980, median_ms=1005, subsecond=1)
    assert budget["subsecond"] == dict(first_progress=2, enter_to_send=2, enter_to_ack=2,
                                       enter_to_banner=2, enter_to_readback=0, final=0)


def test_wait_replay_subtracts_only_exposed_work_and_preserves_paint():
    capture = pair()
    # Each turn reports 540 ms of inference but only 490 ms on this span.
    # The second paint puts the residual exactly at the one-second boundary.
    capture["records"][1]["dom"]["finalPaint"] = 2860
    report = summarize([capture])
    estimate = report["budget"]["wait_sensitivity_ms"]
    assert estimate == report["sampled_timing"]["wait_sensitivity_ms"]
    assert estimate == dict(
        ack_without_decision_wait=dict(fastest_ms=410, median_ms=410, subsecond=2),
        final_without_decision_wait=dict(fastest_ms=1910, median_ms=2140, subsecond=0),
        final_without_readback_wait=dict(fastest_ms=1030, median_ms=1260, subsecond=0),
        final_without_both_waits=dict(fastest_ms=540, median_ms=770, subsecond=1),
    )


def test_elapsed_budget_at_exactly_one_second():
    b = pair()
    for r in b["records"]:
        r["trace"][-2:] = [[1900, 40]]
        r["observed"] = 1900
        r["dom"].update(ackPaint=1000, finalPaint=2000)
    budget = summarize([b])["budget"]
    assert budget["readback_over_one_second"] == 0
    assert budget["subsecond"]["enter_to_banner"] == 0
    assert budget["subsecond"]["enter_to_ack"] == 2
    assert budget["instant_readback_estimate"] == dict(fastest_ms=1000, median_ms=1000, subsecond=0)


def test_local_progress_distinguishes_readiness_notice_frame_and_visible_feedback():
    capture = pair()
    row = capture["records"][0]
    row["metrics"].update(before_history=1, live_read_lag_ms=8, graph_read_lead_ms=50)
    row.update(correlated_id=True, edge=dict(user_turn=5, custom=183), ws=dict(state_read=220))
    row["dom"].update(progress=201, painted=220)
    assert "live_feedback" not in summarize([capture])
    row["edge"]["state_read"] = 200
    feedback = summarize([capture])["live_feedback"]
    assert feedback["measured"] == feedback["unmeasured"] == 1
    assert feedback["missed_by_stage"] == dict(enter_to_read_start=0, room_read=0, ready_to_notice=0,
                                                notice_to_frame=1, frame_to_paint=0)
    assert feedback["below_limit"] == dict(enter_to_ready=1, enter_to_notice=1, enter_to_frame=0, enter_to_paint=0)
    assert feedback["median_ms"] == dict(enter_to_read_start=72, room_read=80, ready_to_notice=8,
                                         notice_to_frame=40, frame_to_paint=20, enter_to_ready=152,
                                         enter_to_notice=160, enter_to_frame=200, enter_to_paint=220)
    row["correlated_id"] = False
    assert "live_feedback" not in summarize([capture])
    row["correlated_id"] = True
    for frame in (159, 202, False):
        row["edge"]["state_read"] = frame
        with pytest.raises(ValueError):
            summarize([capture])


def test_ack_deadline_counts_only_misses_and_keeps_estimate_separate():
    b = pair()
    row = b["records"][0]
    # Move the start 101 ms later with all other intervals unchanged.
    row["entry_ms"] -= 101
    for name in ("send", "ack", "observed"):
        row[name] -= 101
    for name in ("painted", "ackPaint", "finalPaint"):
        row["dom"][name] -= 101
    for point in row["trace"]:
        point[0] -= 101
    report = summarize([b])
    deadline = report["budget"]["ack_deadline"]
    assert report["response_targets"]["gateway_ack"]["below"] == 1
    assert deadline["missed_by_stage"] == dict(to_plugin=0, setup=0, decision_wait=0,
                                               decision_to_send=1, write_rtt=0)
    assert deadline["estimate_without_entry"] == dict(median_ms=690, below=2)


@pytest.mark.parametrize("durations,stage", [
    ((800, 0, 0, 0, 0), "to_plugin"),
    ((799, 1, 0, 0, 0), "setup"),
    ((200, 20, 580, 0, 0), "decision_wait"),
    ((200, 20, 579, 1, 0), "decision_to_send"),
    ((200, 20, 579, 0, 1), "write_rtt"),
    ((0, 20, 779, 0, 1), "write_rtt"),
])
def test_ack_exact_deadline_counts_last_millisecond(durations, stage):
    from scripts.report_office_power_overlap import _ack_deadline

    keys = ("to_plugin", "setup", "decision_wait", "decision_to_send", "write_rtt")
    row = dict(zip(keys, durations, strict=True), enter_to_ack=sum(durations))
    result = _ack_deadline([row], 800)
    assert sum(result["missed_by_stage"].values()) == result["missed_by_stage"][stage] == 1
    assert result["estimate_without_entry"]["below"] == int(durations[0] > 0)


def test_power_order_uses_matched_differences_and_keeps_ties():
    captures = [pair(), pair(), pair()]
    for capture, times in zip(captures, [(2600, 2300), (2750, 2750), (2450, 2500)], strict=True):
        for row, value in zip(capture["records"], times, strict=True):
            row["dom"]["finalPaint"] = value
    order = summarize(captures)["budget"]["paired_timings"]
    assert order["final"] == dict(first_on_median_ms=2600, second_off_median_ms=2500,
                                   first_slower=1, paired_delta_median_ms=0)
    assert order["to_plugin"]["first_slower"] == 0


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
    assert report["sampled_timing"] == {"turns": 0}
    assert report["sampled_readback_budget"] == {"turns": 0}


def test_sampled_timing_does_not_pool_browser_only_or_drop_unexpected_routes():
    browser, both = pair(), pair()
    for row in browser["records"]:
        del row["sample"]
        row["dom"]["finalPaint"] += 3000
    both["traffic"]["off_host"] = 1
    both["records"][0]["sample"]["links"]["unrecognized_private_endpoint"] = 1
    both["records"][1]["dom"]["finalPaint"] += 20
    # Use a one-shot input and the independent trace to check row alignment.
    trace = offset_trace({"records": browser["records"] + both["records"]})
    report = summarize(iter([browser, both]), field_trace=trace)
    assert report["turns"] == 4 and report["services"]["unexpected"] == 1
    assert report["network"]["browser_off_host"] == 1
    measured = report["sampled_timing"]
    assert measured["turns"] == report["services"]["sampled"] == 2
    assert measured["median_ms"]["final"] == 2410
    key = "final_without_both_waits"
    assert measured["wait_sensitivity_ms"][key]["median_ms"] == 550
    assert report["budget"]["wait_sensitivity_ms"][key]["median_ms"] == 2050
    assert measured["decision_split"] == dict(
        enter_to_decision_median_ms=740, decision_to_ack_median_ms=160,
        decision_to_final_median_ms=1670, decision_to_final_fastest_ms=1660, decision_to_final_subsecond=0)
    assert report["budget"]["decision_split"]["decision_to_final_median_ms"] == 3170
    assert report["sampled_readback_budget"]["zero_last_gap_median_final_ms"] == 2130
    assert report["readback_budget"]["turns"] == 4 and report["sampled_readback_budget"]["turns"] == 2
    assert measured["median_ms"]["optimistic_saving"] == 45
    assert measured["median_ms"]["optimistic_final"] == 2365
    assert measured["optimistic_fastest_final_ms"] == 2355
    assert measured["optimistic_subsecond_final"] == 0
    assert measured["prior_poll_started_after_1s"] == 2
    assert measured["prior_poll_started_after_2s"] == 0
    assert "unrecognized_private_endpoint" not in json.dumps(report)


def test_call_sensitivity_preserves_state_lag_and_caps_parallel_work():
    b = pair()
    # The two calls take 585 ms including 540 ms of inference. Only five
    # catalog ms and twenty room ms can be removed before the first ACK.
    first, second = b["records"]
    first_ms = measure(first)
    assert first_ms["calls_excluding_inference"] == 45
    assert first_ms["optimistic_saving"] == 5 + 20 + 20
    assert first_ms["optimistic_ack"] == 855
    assert first_ms["optimistic_final"] - first_ms["optimistic_ack"] == 1500
    second["metrics"]["early_join_ms"] = 0
    assert measure(second)["optimistic_saving"] == 40
    # Earlier versions recorded no join. Their optimistic estimate may
    # remove the full catalog residual, unlike a measured zero wait.
    del second["metrics"]["early_join_ms"], second["metrics"]["early_overlap_ms"]
    second["entry_ms"] -= 100
    second["metrics"]["room_read_to_decision_ms"] += 100
    report = summarize([b])
    assert report["turns_with_join"] == 1
    assert report["optimistic_subsecond_ack"] == 2 and report["optimistic_subsecond_final"] == 0
    assert report["optimistic_fastest_final_ms"] == 2335
    assert report["total_ms"] == dict(final=4800, ack_to_readback=2740, write_rtt=40,
                                      calls_excluding_inference=90, optimistic_saving=110)


def test_refuse_an_impossible_join_before_reporting_savings():
    b = pair()
    b["records"][1]["metrics"]["early_join_ms"] = 45
    with pytest.raises(ValueError, match="overlapping join"):
        summarize([b])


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


def test_750_ms_window_counts_only_observed_and_unambiguous_reads():
    b = pair()
    result = summarize([b])["poll_start_740_to_900_ms"]
    assert result["turns_with_one_poll"] == 0 and result["median_read_ms"] is None
    one, two = b["records"]
    one["trace"][4:] = [[1690, 40]]
    one["observed"] = 1690
    two["trace"].insert(4, [1670, 20])
    assert summarize([b])["poll_start_740_to_900_ms"] == dict(
        turns_with_one_poll=2, first_changed=1, median_read_ms=30, latest_next_start_ms=1000)
    two["trace"].insert(5, [1760, 20])
    assert summarize([b])["poll_start_740_to_900_ms"]["turns_with_one_poll"] == 1


def test_separates_field_setup_from_upstream_using_only_aggregate_offsets():
    b = pair()
    evidence = dict(records=[[30, 130, 20, 1500, 6], [35, 136, 20, 1505, 6]],
                    hardware_writes=0, same=True, private="do not publish")
    result = summarize([b], field=evidence)
    assert result["field"] == dict(turns=2, median_decision_to_field_ms=27,
                                   max_decision_to_field_ms=30, over_one_second=0,
                                   median_field_to_first_read_ms=12.5)
    assert "do not publish" not in json.dumps(result)
    assert "field" not in summarize([b])


@pytest.mark.parametrize("bad", [
    dict(same=False), dict(hardware_writes=1), dict(records=[]),
    dict(records=[[30, 130, 20, 1500, 7]] * 2),
    dict(records=[[30, 130, 20, 1502, 6]] * 2),
    dict(records=[[28, 130, 20, 1500, 6]] * 2),
    dict(records=[[30, 130, 21, 1500, 6]] * 2),
    dict(records=[[True, 130, 20, 1500, 6]] * 2),
    dict(records=[[65, 165, 20, 1535, 6]] * 2),
    dict(records=[[19, 119, 20, 1489, 6]] * 2),
])
def test_reject_unmatched_field_timings(bad):
    field = dict(records=[[30, 130, 20, 1500, 6]] * 2, hardware_writes=0, same=True)
    with pytest.raises(ValueError, match="field"):
        summarize([pair()], field={**field, **bad})


def offset_trace(b):
    return dict(same=True, hardware_writes=0,
                records=[[[end - r["ack"], ms] for end, ms in r["trace"]] for r in b["records"]])


def test_independent_monotonic_trace_preserves_ack_and_final_observation():
    b = pair()
    t = offset_trace(b)
    original = summarize([b])
    # Truncation of wall time is independent of duration rounding.
    b["records"][1]["trace"][3][0] -= 1
    with pytest.raises(ValueError, match="out-of-order"):
        summarize([b])
    assert summarize([b], field_trace=t) == original
    assert b["records"][1]["trace"][3] == [929, 30]
    t["records"][1][3][0] -= 1
    with pytest.raises(ValueError, match="out-of-order"):
        summarize([b], field_trace=t)


@pytest.mark.parametrize("index,value", [
    (0, [-102, 20]), (1, [-35, 41]), (2, [1, 0]), (3, [True, 30]), (3, [30, 30, 0]),
    (4, [1050, False]), (5, [1371, 40]),
])
def test_mismatched_monotonic_evidence_is_rejected(index, value):
    b = pair()
    t = offset_trace(b)
    t["records"][0][index] = value
    with pytest.raises(ValueError, match="field"):
        summarize([b], field_trace=t)


def test_prepared_identity_counts_only_the_interval_after_the_decision():
    b = pair()
    early = dict(both=13, to_worker=1)
    full = dict(names=22, probe=18, both=23, to_worker=2)
    b["records"][0]["prepared_identity_ms"] = early.copy()
    b["records"][1]["preflight_ms"] = full.copy()
    evidence = dict(same=True, hardware_writes=0,
                    records=[[early, 10, 130, 20, 1500, 6], [full, 15, 136, 20, 1505, 6]])
    out = summarize([b], field=evidence)["field"]
    assert out["prepared_identity_turns"] == out["preflight_turns"] == 1
    assert out["median_prepared_identity_ms"] == early
    assert out["median_preflight_ms"] == full
    b["records"][0]["preflight_ms"] = full.copy()
    with pytest.raises(ValueError, match="preflight"):
        summarize([b], field=evidence)
    del b["records"][0]["preflight_ms"]
    b["records"][0]["prepared_identity_ms"]["to_worker"] = True
    with pytest.raises(ValueError, match="preflight"):
        summarize([b], field=evidence)


def test_preflight_uses_first_read_start_and_concurrent_components():
    b = pair()
    times = dict(names=22, probe=18, both=23, to_worker=2)
    b["records"][0]["preflight_ms"] = times.copy()
    evidence = dict(same=True, hardware_writes=0,
                    records=[[times, 10, 130, 20, 1500, 6], [35, 136, 20, 1505, 6]])
    out = summarize([b], field=evidence, field_trace=offset_trace(b))["field"]
    assert out["median_field_to_first_read_ms"] == 12.5
    assert out["preflight_turns"] == 1 and out["median_preflight_ms"] == times
    b["records"][0]["preflight_ms"]["both"] += 1
    with pytest.raises(ValueError, match="preflight"):
        summarize([b], field=evidence)


@pytest.mark.parametrize("change", [
    dict(probe=21), dict(both=-1), dict(names=True), dict(to_worker=60_001), dict(extra=1), dict(both=40)
])
def test_impossible_or_unrecognized_preflight(change):
    b = pair()
    times = {**dict(names=20, probe=15, both=20, to_worker=1), **change}
    b["records"][0]["preflight_ms"] = times
    evidence = dict(same=True, hardware_writes=0,
                    records=[[times, 10, 130, 20, 1500, 6], [35, 136, 20, 1505, 6]])
    with pytest.raises(ValueError, match="preflight"):
        summarize([b], field=evidence)


def test_decision_split_measures_each_turn_and_excludes_exactly_one_second():
    from scripts.report_office_power_overlap import _decision_split

    rows = [dict(enter_to_send=d + 100, decision_to_send=100, enter_to_ack=d + 120, final=d + tail)
            for d, tail in [(200, 1800), (900, 999), (1300, 1000)]]
    split = _decision_split(rows)
    assert split["enter_to_decision_median_ms"] == 900
    assert split["decision_to_final_median_ms"] == 1000
    assert split["decision_to_final_subsecond"] == 1
    assert split["decision_to_ack_median_ms"] == 120


def test_three_response_targets_exclude_local_echo_and_readback():
    batch = pair()
    for i, row in enumerate(batch["records"]):
        row["dom"].update(local=1, painted=199 + i)
        row["entry_ms"] -= 101 - i
        for k in ("send", "ack", "observed"):
            row[k] -= 101 - i
        for sample in row["trace"]:
            sample[0] -= 101 - i
    targets = summarize([batch])["response_targets"]
    assert targets["first_progress"] == dict(limit_exclusive_ms=200, measured=2, below=1, median_ms=199.5)
    assert targets["gateway_ack"] == dict(limit_exclusive_ms=800, measured=2, below=1, median_ms=799.5)
    needed = summarize([batch])["needed_on_missed_turns"]
    one_late = dict(missed=1, minimum_ms=1, median_ms=1, maximum_ms=1)
    assert needed == dict(first_progress=one_late, gateway_ack=one_late)
    assert targets["optical_change"] == dict(limit_exclusive_ms=1000, measured=0, below=0,
                                              at_or_above=0, uncertain=0, missing=2)


def test_read_sensitivity_never_promotes_estimates_to_acceptance():
    batch = pair()
    # The first turn would land exactly at the limit with both reads erased.
    # The second already meets it. Neither can count as newly passing.
    for row, shift in zip(batch["records"], (40, 125), strict=True):
        row["entry_ms"] -= shift
        for key in ("send", "ack", "observed"):
            row[key] -= shift
        for sample in row["trace"]:
            sample[0] -= shift
    report = summarize([batch])
    projected = report["prewrite_read_budget"]
    assert projected["turns"] == 2 and projected["actual_below"] == 1
    assert projected["estimate_without_both"] == dict(
        median_read_ms=60, median_ack_ms=757.5, newly_below=0, still_late=1, median_remaining_ms=1)
    assert projected["estimate_without_first"]["median_remaining_ms"] == 41
    assert projected["estimate_without_second"]["median_remaining_ms"] == 21
    assert report["response_targets"]["gateway_ack"]["below"] == 1
    assert report["response_targets"]["optical_change"]["measured"] == 0


def test_read_sensitivity_subtracts_same_turn_intervals_and_then_aggregates():
    from scripts.report_office_power_overlap import _prewrite_read_budget

    rows = [dict(enter_to_ack=ack, first_read=a, second_read=b)
            for ack, a, b in [(883, 28, 51), (726, 30, 58), (820, 21, 2), (810, 5, 11)]]
    result = _prewrite_read_budget(rows, 800)
    assert result["estimate_without_first"]["newly_below"] == 1
    assert result["estimate_without_second"]["newly_below"] == 1
    assert result["estimate_without_both"] == dict(
        median_read_ms=51, median_ack_ms=795.5, newly_below=2, still_late=1, median_remaining_ms=5)
    all_pass = _prewrite_read_budget(rows[1:], 800)["estimate_without_both"]
    assert all_pass["still_late"] == 0 and all_pass["median_remaining_ms"] is None


def test_response_shortfall_excludes_on_time_turns_and_handles_no_misses():
    from scripts.report_office_power_overlap import _deadline_gap

    rows = [{"paint": t} for t in (20, 180, 190, 199, 200, 274, 340)]
    assert _deadline_gap(rows, "paint", 200) == dict(missed=3, minimum_ms=1, median_ms=75, maximum_ms=141)
    assert _deadline_gap(rows, "paint", 400) == dict(missed=0, minimum_ms=None, median_ms=None, maximum_ms=None)


def optical_pair():
    batch = pair()
    batch["records"][0]["clock"] = 1700000001000
    batch["records"][1]["clock"] = 1700000006000
    video = dict(clock=1700000001000, open=True, source="same_video", press_before_us=50000,
                 press_after_us=60000, change_before_us=1030000, change_after_us=1040000)
    return batch, video


def test_direct_milestones_do_not_count_receipt_as_device_progress_or_ack_as_light():
    batch, video = optical_pair()
    row = batch["records"][0]
    row["edge"] = {"user_turn": 5, "execution.state": 51}
    row.update(correlated_id=True, scope=[["execution.state", True, True, True, True]])
    row["dom"].update(receipt=80, receiptPaint=100, progress=300)
    result = milestones([batch], optical=[video])
    assert result["server_receipt"]["below_200_ms"] == result["server_receipt"]["unobserved"] == 1
    assert result["targets"]["first_progress"]["below"] == 0
    assert result["targets"]["gateway_ack"]["below"] == 0
    assert result["targets"]["optical_change"]["missing"] == 1
    assert result["median_ms"]["gateway_rtt"] == 20
    assert result["median_ms"]["after_ack"] == 1370
    assert result["detailed_timing_rejections"] == 0
    assert str(video["clock"]) not in json.dumps(result)


def test_send_budget_keeps_physical_evidence_separate():
    batch = pair()
    row = batch["records"][1]
    row.update(send=1000, ack=1030)
    row["trace"][2:4] = [[1030, 0], [1060, 30]]
    row["dom"]["ackPaint"] = 1050
    report = milestones([batch])
    assert report["targets"]["optical_change"]["missing"] == 2
    assert report["send_budget"] == dict(
        at_or_past_ack_limit_before_send=2, at_or_past_light_limit_before_send=1,
        positive_light_margin_count=1, largest_positive_light_margin_ms=120,
        median_decision_to_send_ms=200, median_decision_limit_exclusive_ms=575,
    )


def test_send_budget_has_no_margin_when_all_sends_are_late():
    batch = pair()
    for row in batch["records"]:
        row.update(send=1600, ack=1610)
        row["trace"][2:4] = [[1610, 0], [1640, 30]]
        row["dom"]["ackPaint"] = 1650
    budget = milestones([batch])["send_budget"]
    assert budget["largest_positive_light_margin_ms"] is None
    assert budget["median_decision_limit_exclusive_ms"] == -70


def test_legacy_first_read_is_reported_as_rejected_no_invented_start():
    batch = pair()
    batch["records"][1]["trace"][3][1] += 1
    with pytest.raises(ValueError, match="out-of-order power trace"):
        summarize([batch])
    result = milestones([batch])
    assert result["scope"] == "direct_milestones_only"
    assert result["detailed_timing_rejections"] == 1
    assert result["median_ms"]["enter_to_ack"] == 900 and result["median_ms"]["readback"] == 2270
    assert result["targets"]["optical_change"]["measured"] == 0
    assert result["server_receipt"] is None
    assert "readback_budget" not in result


@pytest.mark.parametrize("change", [
    lambda r: r["trace"][3].__setitem__(1, 32),
    lambda r: r["trace"][1].__setitem__(1, 66),
    lambda r: r["trace"][2].__setitem__(0, 899),
    lambda r: r["trace"][-1].__setitem__(0, 2271),
    lambda r: r.update(state_verified=False),
    lambda r: r.update(clock=1700000001000),
    lambda r: r["dom"].update(receipt=90),
])
def test_milestones_reject_mismatched_evidence(change):
    batch, _ = optical_pair()
    change(batch["records"][1])
    with pytest.raises(ValueError):
        milestones([batch])


@pytest.mark.parametrize("end,category", [(1049999, "below"), (1050000, "uncertain"), (1070000, "at_or_above")])
def test_physical_timing_counts_only_proven_bounds(end, category):
    batch, video = optical_pair()
    video.update(change_before_us=end - 10000, change_after_us=end)
    targets = summarize([batch], optical=[video])["response_targets"]
    physical = targets["optical_change"]
    assert physical["missing"] == physical["measured"] == physical[category] == 1
    assert sum(physical[k] for k in ("below", "at_or_above", "uncertain")) == 1
    assert str(video["clock"]) not in json.dumps(targets)


@pytest.mark.parametrize("change", [dict(clock=17), dict(open=1), dict(open=False),
                                    dict(source="gateway_ack"), dict(press_after_us=True),
                                    dict(press_before_us=-1), dict(change_before_us=1),
                                    dict(change_after_us=1030000), dict(extra=3)])
def test_unmatched_or_inconsistent_optical_evidence_is_rejected(change):
    batch, video = optical_pair()
    with pytest.raises(ValueError):
        summarize([batch], optical=[{**video, **change}])


def test_unmatched_or_duplicate_turns_never_count_twice():
    batch, video = optical_pair()
    with pytest.raises(ValueError):
        summarize([pair()], optical=[video])
    with pytest.raises(ValueError):
        summarize([batch], optical=[video, video])
    with pytest.raises(ValueError):
        summarize([batch, batch], optical=[video])
    batch["restored"] = False
    with pytest.raises(ValueError):
        summarize([batch], optical=[video])
