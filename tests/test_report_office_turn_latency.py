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


def test_query_positions_reset_per_capture_and_do_not_include_writes():
    a, b, c = query(), query(), query()
    a["entry_ms"] += 400
    a["dom"]["finalPaint"] += 400
    b["dom"]["finalPaint"] = 990
    result = summarize(iter([capture(a, b), capture(power(), writes=1), capture(c)]))
    positions = result["query"]["by_capture_position"]
    assert positions["first"] == dict(count=2, enter_to_render_median_ms=1250, to_plugin_median_ms=450,
                                      model_median_ms=660, outside_model_median_ms=590, render_under_1s=0)
    assert positions["subsequent"] == dict(count=1, enter_to_render_median_ms=990, to_plugin_median_ms=250,
                                           model_median_ms=660, outside_model_median_ms=330, render_under_1s=1)
    assert "by_capture_position" not in result["lamp_power"]
    assert "subsequent" not in summarize([capture(c)])["query"]["by_capture_position"]


def test_subsecond_budget_separates_gateway_ack_from_final_readback():
    result = summarize([capture(power(), writes=1)])["lamp_power"]
    assert result["ack_budget"] == dict(count=1, minimum_saving_median_ms=227,
                                        model_headroom_median_ms=433, outside_model_at_least_1s=0)
    assert result["render_budget"] == dict(count=1, minimum_saving_median_ms=2501,
                                           model_headroom_median_ms=-1841, outside_model_at_least_1s=1)
    assert "render_budget_by_position" not in result


def test_subsecond_budget_pairs_observations_and_respects_strict_boundary():
    a, b, c = query(), query(), query()
    a["dom"]["finalPaint"] = 999
    b["dom"]["finalPaint"] = 1000
    b["metrics"]["room_model_inference_ms"] = 100
    c["dom"]["finalPaint"] = 1660
    result = summarize([capture(a, b), capture(c)])["query"]
    # The three model budgets are 660, 99 and -1. Independent medians
    # would assign 659 ms, masking how little headroom the second turn has.
    assert result["render_budget"] == dict(count=3, minimum_saving_median_ms=1,
                                           model_headroom_median_ms=99, outside_model_at_least_1s=1)
    groups = result["render_budget_by_position"]
    assert groups["first"]["model_headroom_median_ms"] == 329.5
    assert groups["subsequent"]["minimum_saving_median_ms"] == 1
    assert "ack_budget" not in result


def test_outside_model_time_is_paired_per_query():
    a, b, c = query(), query(), query()
    a["metrics"]["room_model_inference_ms"] = 200
    b["metrics"]["room_model_inference_ms"] = 400
    b["dom"]["finalPaint"] += 400
    result = summarize([capture(a), capture(b), capture(c)])["query"]
    assert result["outside_model_median_ms"] == 850
    assert result["by_capture_position"]["first"]["outside_model_median_ms"] == 850


def test_total_is_per_turn_not_sum_of_stage_medians():
    a, b, c = query(), query(), query()
    a["entry_ms"] += 100
    b["metrics"]["before_room_read"] += 100
    for row in (a, b, c):
        row["dom"]["finalPaint"] += 100
    result = summarize([capture(a, b, c)])["query"]
    assert sum(result["median_ms"].values()) == 1050
    assert result["enter_to_render_median_ms"] == 1150


def test_share_uses_total_wait_and_keeps_reads_and_writes_separate():
    short, long = power(), power()
    short["observed"], short["dom"]["finalPaint"] = 2226, 2500
    long["observed"], long["dom"]["finalPaint"] = 2225, 4500
    report = summarize([capture(query()), capture(short, long, writes=2)])
    write = report["lamp_power"]
    assert sum(write["stage_total_ms"].values()) == write["elapsed_total_ms"] == 7000
    assert write["stage_total_ms"]["ack_to_observation"] == 1999
    assert write["stage_share_percent"]["ack_to_observation"] == 28.56
    assert write["stage_at_least_1s"]["ack_to_observation"] == 1
    assert write["stage_at_least_1s"]["observation_to_render"] == 1
    read = report["query"]
    assert read["stage_total_ms"]["model"] == 660
    assert read["stage_share_percent"]["model"] == 62.86
    assert "ack_to_observation" not in read["stage_total_ms"]


def test_zero_duration_has_no_time_share():
    row = query()
    row["dom"]["finalPaint"] = row["entry_ms"] = 0
    row["metrics"] = dict.fromkeys(row["metrics"], 0)
    result = summarize([capture(row)])["query"]
    assert result["elapsed_total_ms"] == 0
    assert result["stage_share_percent"] is None


def test_decision_to_send_breakdown_only_counts_traced_turns():
    # Decision at 980. Two checks then a send at 1210 and an ACK at 1226.
    row = dict(power(), trace=[[1110, 20], [1200, 40], [1226, 0], [1260, 34], [3400, 15]])
    report = summarize([capture(row, power(), writes=2)])["lamp_power"]
    assert report["count"] == 2
    assert report["before_send"] == dict(count=1, median_ms=dict(
        decision_to_first_read=110, first_read=20, between_reads=50, second_read=40, last_read_to_send=10))
    assert sum(report["before_send"]["median_ms"].values()) == report["median_ms"]["decision_to_send"]
    assert report["enter_to_render_median_ms"] == 3500
    assert "before_send" not in summarize([capture(power(), writes=1)])["lamp_power"]


def test_separate_read_calls_from_polling_gaps_without_counting_the_last_read_twice():
    start = [[1110, 20], [1200, 40], [1226, 0]]
    row = dict(power(), trace=start + [[1250, 24], [2226, 101], [3400, 550]])
    report = summarize([capture(row, power(), writes=2)])["lamp_power"]["after_ack"]
    assert report == dict(count=1, reads=3, median_reads=3, first_read_matched=0,
                          prior_reply_at_or_after_1s=1, last_prior_reply_median_ms=1000,
                          median_ms=dict(read_calls=675, outside_reads=1499, gap_before_final=624, final_read=550))
    row["trace"] = start + [[3400, 2174]]
    report = summarize([capture(row, writes=1)])["lamp_power"]["after_ack"]
    assert report["last_prior_reply_median_ms"] is None and report["first_read_matched"] == 1
    assert report["median_ms"] == dict(read_calls=2174, outside_reads=0, gap_before_final=0, final_read=2174)
    assert "after_ack" not in summarize([capture(power(), writes=1)])["lamp_power"]


@pytest.mark.parametrize("trace", [
    None, [], [[1110, 20], [1200, 40], [1226, 0]],
    [[1110, True], [1200, 40], [1226, 0], [3400, 15]],
    [[1110, 131], [1200, 40], [1226, 0], [3400, 15]],
    [[1110, 20], [1200, 91], [1226, 0], [3400, 15]],
    [[1110, 20], [1211, 40], [1226, 0], [3400, 15]],
    [[1110, 20], [1200, 40], [1225, 0], [3400, 15]],
    [[1110, 20], [1200, 40], [1226, 1], [3400, 15]],
    [[1110, 20], [1200, 40], [1226, 0], [1250, 25], [3400, 15]],
    [[1110, 20], [1200, 40], [1226, 0], [3399, 15]],
])
def test_inconsistent_trace_cannot_support_a_breakdown(trace):
    with pytest.raises(ValueError):
        summarize([capture(dict(power(), trace=trace), writes=1)])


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


def with_push():
    rows = [{**power(), "open": state, "clock": start}
            for start, state in [(10000, True), (15000, False)]]
    note = dict(scan=[[9900, False]], matches=2, closed=False, duration=10000, unknown=0,
                updates=[[13400, True], [18600, False]])
    return dict(**capture(*rows, writes=2), listener_ready=True, listener_exit=0, notification=note)


def test_compare_push_to_poll_on_same_clock_without_mixing_other_turns():
    data = with_push()
    write = summarize([data, capture(power(), writes=1)])["lamp_power"]
    assert write["count"] == 3
    assert write["paired_listener"] == dict(count=2, ack_to_push_median_ms=2274,
                                             push_minus_poll_median_ms=100, poll_first=1,
                                             push_first=0, same_millisecond=1)
    data["notification"]["updates"][0][0] = 11211
    pair = summarize([data])["lamp_power"]["paired_listener"]
    assert pair["push_first"] == 1 and pair["push_minus_poll_median_ms"] == -994.5
    assert pair["ack_to_push_median_ms"] == 1179.5


@pytest.mark.parametrize("bad", [
    {"updates": [[13400, True]]}, {"updates": [[13400, True], [18500, True]]},
    {"updates": [[13400, True], [18500, 0]]}, {"updates": [[11000, True], [18400, False]]},
    {"updates": [[15400, True], [18400, False]]}, {"unknown": 1}, {"matches": 3},
    {"closed": True}, {"duration": 1000}, {"scan": [[9900, True]]},
])
def test_reject_missing_ambiguous_or_late_events(bad):
    data = with_push()
    data["notification"].update(bad)
    with pytest.raises(ValueError):
        summarize([data])


def test_listener_must_complete_on_a_restored_power_run():
    data = with_push()
    for bad in ({"listener_exit": 1}, {"listener_ready": False}, {"notification": None},
                {"records": [query()], "hardware_writes": 0}):
        with pytest.raises(ValueError):
            summarize([{**data, **bad}])


def test_count_only_sampled_turns_and_leave_observation_gaps_visible():
    data = capture(query(), query())
    traffic = dict(http=5, ws=2, off_host=1)
    data["traffic"] = traffic
    other = {**capture(query()), "traffic": dict(http=9, ws=3, off_host=0)}
    data["records"][0]["sample"] = dict(samples=6, gap=41, links={"model_link_ssh": 5, "private": 2})
    data["records"][1]["sample"] = dict(samples=9, gap=34, links={"web_loop_peer": 9})
    result = summarize([data, other, capture(query())])
    assert result["network"] == dict(browser_http=14, browser_ws=5, browser_off_host=1,
                                     samples=15, sampled_turns=2, link_local_model_ssh=5,
                                     max_gap_ms=41, browser_captures=2)
    assert "private" not in json.dumps(result)
    assert "network" not in summarize([capture(query())])


@pytest.mark.parametrize("bad", [
    {"samples": 0}, {"gap": -2}, {"links": {"model_link_ssh": 11}},
    {"links": {"other": False}}, {"links": None},
])
def test_reject_invalid_network_measurements(bad):
    row = query()
    row["sample"] = {**dict(samples=10, gap=25, links={}), **bad}
    data = {**capture(row), "traffic": dict(http=5, ws=2, off_host=0)}
    with pytest.raises(ValueError):
        summarize([data])


def test_snapshot_overlap_accounts_for_the_slower_call_and_available_lead_per_turn():
    def snapshot(t):
        return {"user_turn": 5, "execution.state": 10, "turn.started": 15, "state_snapshot": t}

    a, b, c = query(), query(), power()
    a["ws"] = snapshot(219)  # 51 ms of lead, but moving only the catalog can save at most 50.
    b["ws"] = snapshot(25)
    b["metrics"]["room_read"] = 160
    c["ws"] = snapshot(25)
    result = summarize([capture(a, b, query()), capture(c, writes=1)])
    key = "hypothetical_snapshot_overlap"
    assert result["query"][key] == dict(
        count=2,
        catalog_only=dict(saved_median_ms=25, render_median_ms=1025, render_under_1s=0),
        catalog_and_read=dict(saved_median_ms=105.5, render_median_ms=944.5, render_under_1s=2),
    )
    assert result["lamp_power"][key]["catalog_and_read"] == dict(
        saved_median_ms=130, render_median_ms=3370, render_under_1s=0, ack_median_ms=1096, ack_under_1s=0)
    assert key not in summarize([capture(query())])["query"]
    b["metrics"]["room_read"] = 711
    with pytest.raises(ValueError, match="outside decision window"):
        summarize([capture(b)])


def test_initial_calls_are_compared_per_pair_and_never_added_to_elapsed():
    a, b, c, d = query(), query(), query(), query()
    b["metrics"].update(room_read=130, scene_catalog=130)
    c["metrics"].update(room_read=188, scene_catalog=60)
    del d["metrics"]["scene_catalog"]
    result = summarize([capture(a, b, c, d)])["query"]
    assert result["initial_calls"] == dict(count=3, room_read_median_ms=130, scene_catalog_median_ms=130,
                                            room_read_longer=1, room_read_equal=1)
    assert sum(result["stage_total_ms"].values()) == result["elapsed_total_ms"] == 4200
    assert "initial_calls" not in summarize([capture(d)])["query"]
    b["metrics"]["room_read"] = True
    with pytest.raises(ValueError):
        summarize([capture(b)])


def test_ack_progress_lag_only_counts_pairs_with_the_actual_display_event():
    a, b, c = power(), power(), power()
    b["dom"]["ackPaint"] = b["ack"] + 43
    c["dom"]["ackPaint"] = c["ack"] + 63
    result = summarize([capture(a, b, c, writes=3)])["lamp_power"]
    assert result["ack_to_progress_median_ms"] == 53
    assert result["ack_progress_count"] == 2
    assert summarize([capture(a, writes=1)])["lamp_power"]["ack_to_progress_median_ms"] is None


def test_entry_frames_partition_only_covered_turns_without_double_counting():
    first, incomplete, last = query(), query(), power()
    first["ws"] = {"user_turn": 19, "execution.state": 63, "turn.started": 106, "state_snapshot": 145}
    incomplete["ws"] = {"user_turn": 7, "turn.started": 22}
    last["ws"] = {key: 40 for key in first["ws"]}
    result = summarize([capture(first, incomplete, query()), capture(last, writes=1)])
    assert result["query"]["entry_events"] == dict(
        count=1, total_ms=250,
        median_ms=dict(enter_to_user_frame=19, user_frame_to_execution=44,
                       execution_to_start=43, start_to_snapshot=39, snapshot_to_plugin=105),
    )
    assert result["query"]["elapsed_total_ms"] == 3150
    assert result["lamp_power"]["entry_events"]["median_ms"]["snapshot_to_plugin"] == 210
    assert "entry_events" not in summarize([capture(incomplete)])["query"]


@pytest.mark.parametrize("bad", [None, -1, False, "140", 99, 251])
def test_reject_bad_observed_snapshot_time(bad):
    row = query()
    row["ws"] = {"user_turn": 20, "execution.state": 60, "turn.started": 100, "state_snapshot": bad}
    with pytest.raises(ValueError):
        summarize([capture(row)])


def test_edge_network_time_and_observer_lag_use_different_samples():
    first, second, historical = query(), query(), query()
    observed = {"user_turn": 49, "execution.state": 71, "turn.started": 102, "state_snapshot": 120}
    browser = dict(observed, user_turn=3)
    first.update(ws=observed, edge=browser, calibrated=1)
    second.update(edge=dict(browser, user_turn=1), calibrated=2)
    historical["ws"] = dict(observed, user_turn=31)
    report = summarize([capture(first, second, historical)])["query"]
    assert report["entry_events"]["median_ms"]["enter_to_user_frame"] == 40
    assert report["browser_entry_events"]["median_ms"]["enter_to_user_frame"] == 2
    assert report["send_callback_lag"] == {"pairs": 1, "median_ms": 46}
    assert report["elapsed_total_ms"] == 3150
    assert report["stage_total_ms"]["to_plugin"] == 750


@pytest.mark.parametrize("calibrated", [0, -1, False])
def test_edge_intervals_require_a_handshake_clock(calibrated):
    row = query()
    row.update(edge={"user_turn": 4, "execution.state": 70, "turn.started": 100, "state_snapshot": 150},
               calibrated=calibrated)
    with pytest.raises(ValueError):
        summarize([capture(row)])


def test_read_progress_uses_visible_paint_and_only_matched_room_intervals():
    slow_start, equal, late, no_paint, historical = (query() for _ in range(5))
    slow_start["entry_ms"] += 100
    slow_start["dom"].update(painted=480, finalPaint=1150)
    equal["dom"]["painted"] = 400
    late["dom"]["painted"] = 430
    no_paint["dom"]["progress"] = 320
    historical["dom"]["painted"] = 285
    del historical["metrics"]["scene_catalog"]
    info = summarize([capture(slow_start, equal, late, no_paint, historical)])["query"]
    assert info["progress_count"] == 4
    assert info["read_progress"] == {
        "count": 3, "room_start_to_paint_median_ms": 130, "paint_before_catalog_lower_bound": 1,
    }
    assert "read_progress" not in summarize([capture(historical, no_paint)])["query"]
    equal["dom"]["painted"] = 269
    with pytest.raises(ValueError, match="before room handling"):
        summarize([capture(equal)])


def test_partition_plugin_calls_without_adding_a_parallel_read_or_double_counting_catalog():
    a, b, c = query(), query(), query()
    a["metrics"].update(room_model=570, room_read=120)
    b["metrics"].update(scene_catalog=110, room_model=600)
    c["metrics"].update(scene_catalog=110, room_model=570)
    old, incomplete = query(), query()
    incomplete["metrics"]["room_model"] = 570
    del incomplete["metrics"]["scene_catalog"]
    w = power()
    w["metrics"].update(room_model=580)
    data = summarize([capture(a, b, c, old, incomplete), capture(w, writes=1)])
    split = data["query"]["model_calls"]
    assert split == dict(
        count=3,
        median_ms=dict(catalog_inference=100, catalog_other=10, room_inference=560, room_other=10,
                       outside_calls=10),
        calls_excluding_inference_median_ms=40,
        calls_excluding_inference_max_ms=50,
        calls_excluding_inference_at_least_1s=0,
    )
    assert data["query"]["enter_to_render_median_ms"] == 1050
    assert "model_calls" not in summarize([capture(old, incomplete)])["query"]
    assert data["lamp_power"]["model_calls"]["calls_excluding_inference_median_ms"] == 50
    assert data["lamp_power"]["model_calls"]["median_ms"]["outside_calls"] == 0


def test_optimistic_budget_pairs_partial_receipts_and_preserves_the_state_wait():
    slow, fast, middle, lamp = query(), query(), query(), power()
    slow["metrics"].update(room_model=750, room_read_to_decision_ms=880)
    slow["dom"]["finalPaint"] = 1210
    fast["metrics"]["room_model"] = 560
    fast["dom"]["finalPaint"] = 1029
    middle["metrics"]["room_model"] = 580
    lamp["metrics"]["room_model"] = 580
    result = summarize([capture(query(), slow, fast, query(), middle), capture(lamp, writes=1)])
    # Paired residuals: 990, 999, 1000. Subtracting medians would give 1000.
    assert result["query"]["optimistic_call_budget"] == dict(
        count=3, removed_median_ms=50, render_median_ms=999, render_under_1s=2)
    assert result["lamp_power"]["optimistic_call_budget"] == dict(
        count=1, removed_median_ms=66, render_median_ms=3434, render_under_1s=0,
        ack_median_ms=1160, ack_under_1s=0)
    assert "optimistic_call_budget" not in summarize([capture(query())])["query"]


def test_one_second_of_non_inference_work_is_counted_across_both_calls():
    row = query()
    row["metrics"].update(scene_catalog=600, room_model=1060, room_read_to_decision_ms=1660)
    row["dom"]["finalPaint"] = 2000
    assert summarize([capture(row)])["query"]["model_calls"]["calls_excluding_inference_at_least_1s"] == 1


@pytest.mark.parametrize("invalid", [
    {"room_model": 559}, {"room_model": 581}, {"scene_catalog": 99}, {"room_model": False},
])
def test_reject_inconsistent_model_leg_durations(invalid):
    row = query()
    row["metrics"]["room_model"] = 570
    row["metrics"].update(invalid)
    with pytest.raises(ValueError):
        summarize([capture(row)])


def test_browser_position_does_not_promote_later_query_or_use_incomplete_or_observer_clock():
    times = {"user_turn": 2, "execution.state": 15, "turn.started": 50, "state_snapshot": 170}
    later = dict(query(), calibrated=1, edge=dict(times, state_snapshot=90))
    first = dict(query(), calibrated=1, edge=times)
    incomplete = dict(query(), calibrated=1, edge={"user_turn": 2}, ws=times)
    direct = dict(power(), calibrated=1, edge=times)
    report = summarize([capture(incomplete, later), capture(first), capture(direct, writes=1)])
    groups = report["query"]["browser_entry_events"]["by_capture_position"]
    assert {key: v["count"] for key, v in groups.items()} == {"first": 1, "subsequent": 1}
    assert groups["first"]["median_ms"]["start_to_snapshot"] == 120
    assert groups["subsequent"]["median_ms"]["start_to_snapshot"] == 40
    assert groups["subsequent"]["median_ms"]["snapshot_to_plugin"] == 160
    assert "by_capture_position" not in report["query"]["entry_events"]
    assert "by_capture_position" not in report["lamp_power"]["browser_entry_events"]
    assert "first" not in summarize([capture(query(), later)])["query"]["browser_entry_events"]["by_capture_position"]


def timed_query():
    return dict(query(), checkpoints=[["user", 11], ["context", 31], ["context", 61]])


def workflow(n=1):
    return dict(unchanged=True, hardware_writes=0, seq=5000 + 2 * (n - 1), records=[
        [5000 + 2 * i, [["user", -239], ["context", -219], ["context", -189]],
         [["input", -152], ["SkillsMiddleware.before_agent", -150], ["other", -148],
          ["MemoryMiddleware.before_agent", -140], ["HarnessMemoryMiddleware.before_model", -130],
          ["model", -31]]] for i in range(n)
    ])


def test_same_host_workflow_relative_clocks_reset_per_batch_and_skip_unanchored_writes():
    first, second, third = timed_query(), timed_query(), timed_query()
    history = workflow(4)
    history["records"][-1][2][-1][1] = -99
    batches = [capture(first, second), capture(power(), writes=1), capture(third)]
    assert "workflow_by_position" not in summarize(batches)["query"]
    result = summarize(iter(batches), workflow=history)
    assert "workflow_by_position" not in result["lamp_power"]
    stats = result["query"]["workflow_by_position"]
    assert stats["first"]["count"] == 2
    assert stats["first"]["max_ms"]["model_to_plugin"] == 99
    assert stats["first"]["median_ms"]["model_to_plugin"] == 65
    assert stats["first"]["total_ms"] == 500
    later = stats["subsequent"]
    assert later["count"] == 1
    assert later["median_ms"] == dict(enter_to_user=11, user_to_last_context=50, last_context_to_input=37,
                                      input_to_skills=2, skills_to_memory=10, memory_to_before_model=10,
                                      before_model_to_model=99, model_to_plugin=31)
    assert sum(later["median_ms"].values()) == second["entry_ms"]
    assert "5000" not in json.dumps(stats)


@pytest.mark.parametrize("change", [
    lambda h: h.update(unchanged=False),
    lambda h: h.update(seq=5004),
    lambda h: h.update(hardware_writes=1),
    lambda h: h["records"].pop(),
    lambda h: h["records"].reverse(),
    lambda h: h["records"][0].__setitem__(0, 5002),
    lambda h: h["records"][0][1][1].__setitem__(0, "other"),
    lambda h: h["records"][0][1][1].__setitem__(1, -218),
    lambda h: h["records"][0][1][0].__setitem__(1, -260),
    lambda h: h["records"][0][2][0].__setitem__(1, -190),
    lambda h: h["records"][0][2][-1].__setitem__(1, 1),
    lambda h: h["records"][0][2][-1].__setitem__(1, False),
    lambda h: h["records"][0][2].pop(3),
    lambda h: h["records"][0][2].append(["model", -1]),
])
def test_reject_unpaired_or_unstable_workflow_window(change):
    history = workflow(2)
    change(history)
    with pytest.raises(ValueError):
        summarize([capture(timed_query(), timed_query())], workflow=history)


def test_workflow_cli_checks_alignment_and_keeps_private_fields_out(tmp_path, capsys, monkeypatch):
    h = tmp_path / "private-history.json"
    c = tmp_path / "private-capture.json"
    h.write_text(json.dumps(dict(workflow(), metadata="private-history")), encoding="utf8")
    c.write_text(json.dumps(capture(timed_query())), encoding="utf8")
    monkeypatch.setattr(sys, "argv", ["report", "--workflow", str(h), str(c)])
    main()
    out = capsys.readouterr().out
    assert "private" not in out
    assert json.loads(out)["query"]["workflow_by_position"]["first"]["count"] == 1
    c.write_text(json.dumps(capture(query())), encoding="utf8")
    with pytest.raises(SystemExit):
        main()
    assert "private" not in capsys.readouterr().err
