import json
import sys

import pytest

from scripts.report_office_turn_latency import (
    cache_at_confirmation,
    employee_milestones,
    interactive_pairs,
    interactive_scenes,
    main,
    polling_comparison,
    read_wait_sensitivity,
    readback_window,
    segments,
    signed_pairs,
    summarize,
)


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


def signed_capture():
    rows = []
    for index, ack in enumerate((799, 800)):
        rows.append(dict(
            clock=5000 + index * 3000, open=not index, submitted=True, state_verified=True,
            signed_baseline=True, correlated_id=True, provisional_saved=True, confirmed_saved=True,
            owner_push=True, send=770, ack=ack, fresh_ms=45, observed=1340,
            dom=dict(receiptPaint=110, provisionalPaint=853, finalPaint=1700,
                     visible="visible", visibleEnd="visible", failed=False),
            trace=[[680, 0], [745, 45], [ack, 0], [1080, 30], [1340, 40]],
            ws=dict(final_push=1500), text="never export a turn",
        ))
    rows[0]["trace"].pop(3)
    return capture(*rows, writes=2)


def test_signed_capture_reports_real_reads_and_paint_not_the_provisional_answer():
    report = signed_pairs([signed_capture()])
    assert report["post_ack_queries"]["polls_without_paths"] == 3
    assert report["post_ack_queries"]["counted_polls"] == 0
    assert report["receipt_delivery"] == {"timed_turns": 0, "untimed_turns": 2, "ms": None}
    assert report["turns"] == 2
    assert report["post_ack_polls"] == 3 and report["first_poll_changed"] == 1
    assert report["ack_under_800_ms"] == 1
    assert report["last_old_poll_start_ms"] == {"median": 250, "p90": 250}
    assert report["old_poll_started_at_or_after_ms"]["500"] == 0
    assert "never export" not in json.dumps(report)
    ms = report["ms"]
    assert ms["key_to_ack"] == {"median": 799.5, "p90": 800}
    assert ms["key_to_receipt"]["median"] == 110
    assert ms["pre_write_recheck"]["median"] == 45
    assert ms["key_to_provisional"]["median"] == 853
    assert ms["ack_to_changed_read"]["median"] == 540.5
    assert ms["polls_busy"]["median"] == 55
    assert ms["between_ack_and_change_outside_polls"]["median"] == 485.5
    assert ms["changed_read_to_owner_push"]["median"] == 160
    assert ms["owner_push_to_final_paint"]["median"] == 200
    assert ms["key_to_final_paint"]["median"] == 1700


def signed_control_pair():
    data = signed_capture()
    for row in data["records"]:
        row.update(metrics=dict(room_read=88, scene_catalog=190, room_model=262, control_to_ack=169),
                   prepared_identity_ms=dict(both=7, to_worker=3), verify_ms=4)
    return data


def test_signed_control_separates_overlapping_reads_from_submit_to_header():
    data = signed_control_pair()
    first, second = data["records"]
    second["metrics"]["room_read"] = 205
    second["metrics"]["unrelated"] = "private key"
    assert "private" not in json.dumps(signed_pairs([data]))
    result = signed_pairs([data])["signed_control"]
    assert result["timed_turns"] == 2 and result["room_read_no_longer_than_scene"] == 1
    del second["metrics"]
    result = signed_pairs([data])["signed_control"]
    assert result["timed_turns"] == result["untimed_turns"] == 1
    assert {k: v["median"] for k, v in result["ms"].items()} == {
        "room_read": 88, "scene_request": 190, "room_request": 262,
        "model_requests": 452, "plugin_submit_to_ack": 169, "identity_claim": 7,
        "identity_to_worker": 3, "signed_verification": 4, "signed_to_recheck": 20,
        "live_recheck": 45, "recheck_to_send": 25, "write_round_trip": 29, "other_control": 36,
    }
    del first["metrics"]
    assert signed_pairs([data])["signed_control"]["ms"] is None


@pytest.mark.parametrize("change", [
    lambda r: r.update(metrics=None),
    lambda r: r["metrics"].pop("scene_catalog"),
    lambda r: r["metrics"].update(control_to_ack=132),
    lambda r: r["metrics"].update(room_read=True),
    lambda r: r["prepared_identity_ms"].pop("to_worker"),
    lambda r: r.update(verify_ms=-1),
    lambda r: r.pop("verify_ms"),
])
def test_reject_inconsistent_signed_control_parts(change):
    data = signed_control_pair()
    change(data["records"][0])
    with pytest.raises(ValueError):
        signed_pairs([data])


def with_read_paths():
    data = signed_capture()
    first, second = data["records"]
    first["read_paths"] = [dict(cost=40, same=False, probe_ms=6, parts={"reuse_ms": 34})]
    second["read_paths"] = [
        dict(cost=30, same=True, probe_ms=None, parts={"unchanged_ms": 30}),
        dict(cost=40, same=False, probe_ms=None, parts={"connect_poll_ms": 40}),
    ]
    return data


def test_count_actual_read_paths_including_changed_probes_and_legacy_gaps():
    data = with_read_paths()
    summary = signed_pairs([data])["post_ack_queries"]
    assert summary == {
        "counted_polls": 3, "polls_without_paths": 0, "unclassified_or_fallback_polls": 0,
        "target_only_polls": 1, "pairs_after_probe": 1, "topology_requests": 2,
        "node_requests": 4, "logical_requests": 6, "two_requests_per_counted_poll": 6,
    }
    del data["records"][0]["read_paths"]
    data["records"][1]["read_paths"][1]["parts"] = {"connect_poll_ms": 9, "topology_ms": 15, "node_ms": 16}
    partial = signed_pairs([data])["post_ack_queries"]
    assert partial["polls_without_paths"] == partial["unclassified_or_fallback_polls"] == 1
    assert partial["counted_polls"] == partial["logical_requests"] == 1


def test_fixed_poll_times_credit_only_the_confirming_read():
    data = with_read_paths()
    first, second = data["records"]
    # Both final reads cost 40 ms. One turn also spent 30 ms on a stale
    # poll outside the critical path. Count neither that time nor the gap.
    result = signed_pairs([data])["readback_budget"]
    assert result["first_read_already_changed"] == 1
    assert result["first_stale_queries"]["logical_requests"] == 1
    assert result["first_stale_queries"]["polls_without_paths"] == 0
    assert result["ack_to_second_poll_start_ms"] == {"median": 500, "p90": 500}
    assert result["old_poll_started_at_or_after_1s_from_enter"] == 1
    assert result["estimated_final_paint_ms_if_polls_free_at_fixed_starts"] == {"median": 1660, "p90": 1660}
    assert result["estimated_under_1s_if_polls_free_at_fixed_starts"] == 0
    # Missing paths and fallback reads do not count as known savings.
    del second["read_paths"]
    assert signed_pairs([data])["readback_budget"]["first_stale_queries"]["polls_without_paths"] == 1
    first["trace"].insert(3, [1030, 30])
    first["read_paths"].insert(0, dict(cost=30, same=True, parts={"connect_poll_ms": 10, "node_ms": 20}))
    result = signed_pairs([data])["readback_budget"]
    assert result["old_poll_started_at_or_after_1s_from_enter"] == 2
    assert result["first_stale_queries"]["unclassified_or_fallback_polls"] == 1
    assert result["first_stale_queries"]["logical_requests"] == 0


def test_immediate_changes_do_not_imply_a_second_poll():
    data = signed_capture()
    data["records"][1]["trace"].pop(3)
    result = signed_pairs([data])["readback_budget"]
    assert result["first_read_already_changed"] == 2
    assert result["first_stale_queries"]["polls_without_paths"] == 0
    assert result["ack_to_second_poll_start_ms"] is None
    assert result["old_poll_started_at_or_after_1s_from_enter"] == 0


@pytest.mark.parametrize("change", [
    lambda paths: paths.pop(),
    lambda paths: paths[-1].update(cost=41),
    lambda paths: paths[0].update(same=1),
    lambda paths: paths[0].update(same=False),
    lambda paths: paths[-1].update(parts={"unchanged_ms": 40}),
])
def test_reject_read_paths_inconsistent_with_trace_or_confirmation(change):
    data = with_read_paths()
    change(data["records"][1]["read_paths"])
    with pytest.raises(ValueError):
        signed_pairs([data])


def delivery_marks():
    return dict(accepted_at_ms=801, worker=609, session_lock=609, thread_lock=611,
                access=612, employee=613, agent=614, history=650, checked=651)


def test_delivery_timings_use_dashboard_origin_and_exclude_missing_offsets():
    data = signed_capture()
    data["records"][0]["stages"] = {**delivery_marks(), "unrelated": "never export"}
    data["records"][1]["stages"] = {}
    delivery = signed_pairs([data])["receipt_delivery"]
    assert delivery["timed_turns"] == delivery["untimed_turns"] == 1
    assert {k: v["median"] for k, v in delivery["ms"].items()} == {
        "read_to_worker_done": 70, "worker_done_to_locks": 2, "locks_to_agent": 3,
        "read_history": 36, "match_receipt": 1, "append_and_push": 48, "push_to_paint": 200,
    }
    assert sum(v["median"] for v in delivery["ms"].values()) == 1700 - 1340
    assert "never export" not in json.dumps(delivery)


@pytest.mark.parametrize("bad", [
    None, [], {"worker": 609}, {**delivery_marks(), "accepted_at_ms": 798},
    {**delivery_marks(), "accepted_at_ms": 1341}, {**delivery_marks(), "worker": 538},
    {**delivery_marks(), "session_lock": 608}, {**delivery_marks(), "access": True},
    {**delivery_marks(), "history": 652}, {**delivery_marks(), "checked": 700},
])
def test_delivery_rejects_partial_or_inconsistent_timing(bad):
    data = signed_capture()
    data["records"][0]["stages"] = bad
    with pytest.raises(ValueError):
        signed_pairs([data])


@pytest.mark.parametrize("field", [
    "open", "state_verified", "owner_push", "correlated_id", "signed_baseline",
    "provisional_saved", "confirmed_saved", "submitted",
])
def test_signed_capture_requires_both_complete_verified_turns(field):
    data = signed_capture()
    data["records"][0][field] = False
    with pytest.raises(ValueError):
        signed_pairs([data])


@pytest.mark.parametrize("fault", [
    "duplicate", "overlap", "missing_restore", "bad_trace", "wrong_fresh", "bool",
    "hidden", "early_push", "late_push", "missing_poll", "negative", "false_initial",
])
def test_signed_capture_rejects_ambiguous_times(fault):
    data = signed_capture()
    sample = data["records"][1]
    if fault == "overlap":
        sample["clock"] = 5100
    if fault == "missing_restore":
        data["restored"] = False
    if fault == "bad_trace":
        sample["trace"][3][1] = 281
    if fault == "wrong_fresh":
        sample["fresh_ms"] += 2
    if fault == "bool":
        sample["dom"]["receiptPaint"] = True
    if fault == "hidden":
        sample["dom"]["visibleEnd"] = "hidden"
    if fault == "early_push":
        sample["ws"]["final_push"] = 1339
    if fault == "late_push":
        sample["ws"]["final_push"] = 1701
    if fault == "missing_poll":
        sample["trace"] = sample["trace"][:3]
    if fault == "negative":
        sample["dom"]["receiptPaint"] = -1
    if fault == "false_initial":
        sample["trace"][0][1] = 1
    with pytest.raises(ValueError):
        signed_pairs([data] * (2 if fault == "duplicate" else 1))


def test_signed_cli_does_not_leak_source(tmp_path, capsys, monkeypatch):
    file = tmp_path / "unpublished.json"
    file.write_text(json.dumps(signed_capture()), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["report", "--signed-pairs", str(file)])
    main()
    output = capsys.readouterr().out
    assert json.loads(output)["turns"] == 2 and "never export" not in output and file.name not in output


def test_signed_pairs_time_stale_replies_by_start_and_do_not_invent_old_polls():
    data = signed_capture()
    data["records"][1]["trace"][3] = [1300, 250]
    assert signed_pairs([data])["old_poll_started_at_or_after_ms"]["500"] == 0
    data["records"][1]["trace"].pop(3)
    assert signed_pairs([data])["last_old_poll_start_ms"] is None
    assert signed_pairs([data])["first_poll_changed"] == 2


def test_recheck_estimate_keeps_real_ack_and_excludes_parallel_room_read():
    data = signed_capture()
    for row in data["records"]:
        row["metrics"] = {"room_read": 300}
    report = signed_pairs([data])
    assert report["prewrite_budget"] == {
        "estimated_ack_ms_if_recheck_free": {"median": 754.5, "p90": 755},
        "estimated_under_800_ms_if_recheck_free": 2,
        "already_at_or_over_800_ms_when_recheck_started": 0,
    }
    assert report["ms"]["key_to_recheck_start"]["median"] == 700
    assert report["ack_under_800_ms"] == 1


def test_recheck_deadline_uses_actual_start_and_strict_cutoff():
    data = signed_capture()
    for row, start, ack in zip(data["records"], (799, 800), (845, 846), strict=True):
        row.update(send=start + 45, ack=ack)
        row["trace"][1:3] = [[start + 45, 45], [ack, 0]]
    report = signed_pairs([data])
    assert report["prewrite_budget"] == {
        "estimated_ack_ms_if_recheck_free": {"median": 800.5, "p90": 801},
        "estimated_under_800_ms_if_recheck_free": 0,
        "already_at_or_over_800_ms_when_recheck_started": 1,
    }


def test_poll_budget_counts_observations_at_original_times_including_the_final_read():
    data = signed_capture()
    result = signed_pairs([data])
    assert result["polls_per_turn"] == {"median": 1.5, "p90": 2}
    assert result["confirmed_within_first_n_polls"] == {"1": 1, "2": 2, "3": 2, "4": 2, "8": 2}
    ms = result["ms"]
    assert ms["ack_to_first_poll_start"] == {"median": 375.5, "p90": 501}
    assert ms["unchanged_polls_busy"] == {"median": 15, "p90": 30}
    assert ms["confirming_poll"] == {"median": 40, "p90": 40}


def test_poll_budget_includes_late_turns_even_if_none_fit_within_eight_checks():
    data = signed_capture()
    for row in data["records"]:
        row["trace"][3:] = [[840 + n * 50, 20] for n in range(8)] + [[1340, 50]]
    report = signed_pairs([data])
    assert report["turns"] == 2 and report["post_ack_polls"] == 18
    assert report["polls_per_turn"]["median"] == 9
    assert set(report["confirmed_within_first_n_polls"].values()) == {0}
    assert report["ms"]["unchanged_polls_busy"]["median"] == 160
    assert report["ms"]["confirming_poll"]["median"] == 50


def test_signed_pairs_detect_overlap_between_files_regardless_of_argument_order():
    first, second = signed_capture(), signed_capture()
    for item in second["records"]:
        item["clock"] += 4600
    with pytest.raises(ValueError):
        signed_pairs([second, first])
    for item in second["records"]:
        item["clock"] += 200
    assert signed_pairs([second, first])["turns"] == 4


def test_early_poll_cost_excludes_turns_that_already_confirmed():
    result = signed_pairs([signed_capture()])["early_poll_cost"]
    assert result["1"] == {
        "still_unconfirmed_turns": 1, "stale_polls": 1,
        "stale_read_ms": {"median": 30, "p90": 30}, "stale_read_total_ms": 30,
        "gap_to_next_read_ms": {"median": 220, "p90": 220}, "shortest_gap_ms": 220,
    }
    assert result["2"] == {
        "still_unconfirmed_turns": 0, "stale_polls": 0,
        "stale_read_ms": None, "stale_read_total_ms": 0,
        "gap_to_next_read_ms": None, "shortest_gap_ms": None,
    }


def test_early_poll_cost_counts_busy_time_per_turn_and_keeps_zero_gap():
    data = signed_capture()
    for row in data["records"]:
        row["trace"][3:] = [[900, 50], [1080, 30], [1340, 40]]
    data["records"][1]["trace"][4] = [1300, 60]
    result = signed_pairs([data])["early_poll_cost"]["2"]
    assert result["stale_polls"] == 4 and result["still_unconfirmed_turns"] == 2
    assert result["stale_read_total_ms"] == 190
    assert result["stale_read_ms"] == {"median": 95, "p90": 110}
    assert result["gap_to_next_read_ms"] == {"median": 110, "p90": 220}
    assert result["shortest_gap_ms"] == 0


def interactive(end=20, scene=False):
    def turn(opening):
        return dict(
            opening=opening, submitted=True, approved=True, complete=True, confirmed=True, writes=1,
            card=False, signed_baseline=True, confirmed_pair=True, owns_final=True, owns_ack=True,
            trace=[[460, 0], [500, 35], [540, 0], [780, 14]], send=520, ack=540, observed=780,
            asked=False, fresh_ms=35, frame_ack_ms=[550], progress_ms=561, push_ms=[910], paint_ms=950, message_count=3,
            office_room_timing=dict(room_read=240, early_join_ms=0),
        )

    first, second = turn(True), turn(False)
    if scene:
        second.update(child=True, targets=15, initially_at_goal=14, at_goal=15,
                      verified_writes=1, other_properties_unchanged=True, message_count=2,
                      owns_final=False, owns_ack=False, office_room_timing={})
    return dict(capture(first, second, writes=2), same_owner=True, seq=end)


def test_interactive_includes_missing_breakdown_and_verified_open_with_scene_restore():
    new = interactive(scene=True)
    old = interactive(end=15)
    first = new["records"][0]
    first.update(office_room_timing=dict(room_read=450, early_join_ms=330), paint_ms=None)
    old["records"][1]["paint_ms"] = None
    result = interactive_pairs([new, old])
    assert result["pairs"] == 2 and result["direct_turns"] == 3
    assert result["scene_restores_excluded"] == 1
    assert result["no_initial_read_wait"] == 2
    assert result["unmeasured_final_paint"] == 2
    assert result["ms"]["key_to_final_paint"]["samples"] == 1
    assert result["ms"]["room_read_wait"] == dict(samples=3, median=0, max=330, p90=330)
    assert result["ms"]["pre_write_recheck"]["median"] == 35
    assert result["ms"]["ack_to_changed_read"]["median"] == 240
    # Only remove the observed wait. Keep the live check and overlapped work.
    one = interactive_pairs([new])["ms"]
    assert one["estimated_visible_ack_if_join_free"]["median"] == 561 - 330
    assert "key_to_final_paint" not in one


@pytest.mark.parametrize("field,value", [
    ("confirmed_pair", False), ("signed_baseline", 1), ("owns_ack", False), ("owns_final", False),
    ("asked", True), ("frame_ack_ms", [562]), ("targets", 15), ("push_ms", [779]),
    ("progress_ms", 535), ("fresh_ms", 36), ("message_count", True), ("child", 1),
    ("paint_ms", 890), ("push_ms", [950, 950]), ("observed", 810), ("card", True),
    ("office_room_timing", dict(room_read=900, early_join_ms=480)),
])
def test_interactive_requires_verified_and_ordered_direct_turn(field, value):
    x = interactive()
    x["records"][0][field] = value
    with pytest.raises(ValueError):
        interactive_pairs([x])


@pytest.mark.parametrize("field,value", [
    ("at_goal", 14), ("other_properties_unchanged", False), ("verified_writes", 2),
    ("initially_at_goal", 15), ("confirmed", False), ("writes", True),
])
def test_interactive_requires_scene_restoration(field, value):
    x = interactive(scene=True)
    x["records"][1][field] = value
    with pytest.raises(ValueError):
        interactive_pairs([x])


def test_interactive_reject_repeated_and_overlapping_sequences():
    for captures in ([], [interactive(), interactive()], [interactive(end=17), interactive(end=20)]):
        with pytest.raises(ValueError):
            interactive_pairs(captures)


def test_interactive_cli_redacts_private_fields_and_paths(tmp_path, monkeypatch, capsys):
    x = interactive()
    x["records"][1]["text"] = "private-message"
    path = tmp_path / "private-path.json"
    path.write_text(json.dumps(x), encoding="utf8")
    monkeypatch.setattr(sys, "argv", ["report", "--interactive-pairs", str(path)])
    main()
    printed = capsys.readouterr().out
    assert "private" not in printed and "seq" not in printed
    assert json.loads(printed)["direct_turns"] == 2
    monkeypatch.setattr(sys, "argv", ["report", "--signed-pairs", "--interactive-pairs", str(path)])
    with pytest.raises(SystemExit):
        main()


def local_pair(pair):
    for key in ("before", "after"):
        pair[key] = {"ssh_local": True, "nonlocal_connections": 0}
    pair["traffic"] = {"http": 8, "ws": 1, "off_host": 0}
    return pair


def test_local_milestones_keep_three_independent_enter_anchors():
    a = local_pair(interactive(20))
    b = local_pair(scene_with_question(32))
    a["records"][0].update(progress_ms=1000, paint_ms=None)
    a["records"][1].update(paint_ms=1250)
    result = employee_milestones(iter([b, a]))
    direct = result["direct"]
    assert direct["turns"] == 3
    assert direct["visible_ack"] == {
        "samples": 3, "missing": 0, "under_1s": 2, "ms": {"median": 561, "p90": 1000, "max": 1000},
    }
    assert direct["gateway_change"]["ms"]["median"] == 780
    assert direct["visible_result"] == {
        "samples": 2, "missing": 1, "under_1s": 1, "ms": {"median": 1100, "p90": 1250, "max": 1250},
    }
    assert result["scene"]["turns"] == 1
    assert result["scene"]["visible_result"]["ms"]["median"] == 950


def test_local_milestones_do_not_claim_member_receipt_as_visible_scene():
    scene = employee_milestones([local_pair(interactive(scene=True))])["scene"]
    assert scene["gateway_change"]["samples"] == 1
    assert scene["visible_ack"] == scene["visible_result"] == {"samples": 0, "missing": 1, "under_1s": 0}
    assert employee_milestones([local_pair(interactive())])["scene"]["turns"] == 0


@pytest.mark.parametrize(("key", "field", "value"), [
    ("before", "ssh_local", False), ("after", "nonlocal_connections", 1),
    ("traffic", "ws", 0), ("traffic", "http", False), ("traffic", "off_host", 1),
])
def test_local_milestones_reject_unverified_local_path(key, field, value):
    pair = local_pair(interactive())
    pair[key][field] = value
    with pytest.raises(ValueError):
        employee_milestones([pair])


@pytest.mark.parametrize(("field", "value"), [
    ("owns_ack", 1), ("owns_final", None), ("whole_room_metadata", False),
    ("frame_ack_ms", [572]), ("progress_ms", 539), ("push_ms", [771]), ("paint_ms", 570),
])
def test_local_milestones_reject_unverified_scene_timing(field, value):
    pair = local_pair(scene_with_question())
    pair["records"][1][field] = value
    with pytest.raises(ValueError):
        employee_milestones([pair])


def test_local_milestone_command_reports_only_aggregates(tmp_path, capsys, monkeypatch):
    pair = local_pair(scene_with_question())
    pair["records"][1]["identity"] = "secret-identity"
    path = tmp_path / "secret-filename.json"
    path.write_text(json.dumps(pair))
    monkeypatch.setattr(sys, "argv", ["report", "--milestones", str(path)])
    main()
    output = capsys.readouterr().out
    assert "secret" not in output and json.loads(output) == employee_milestones([pair])
    with pytest.raises(ValueError):
        employee_milestones([pair, pair])


def scene_with_question(end=20):
    x = interactive(end, scene=True)
    x["records"][1].update(message_count=5, owns_ack=True, owns_final=True, asked=True, query_answered=True,
                           whole_room_metadata=True, submitted_question_at_ms=660, answer_visible_ms=200)
    return x


def test_scene_report_keeps_slow_answers_and_counts_missing_stage_timers(tmp_path, monkeypatch, capsys):
    a, b = scene_with_question(), scene_with_question(30)
    b["records"][1].update(answer_visible_ms=1800, office_room_timing=dict(
        scene_catalog=113, scene_request_purpose=129, scene_purpose_overlap_ms=93, private=77777))
    result = interactive_scenes([b, a])
    assert result["verified_scenes"] == 2
    assert result["question_visible_before_room_result"] == result["ack_and_answer_both_under_one_second"] == 1
    times = result["ms"]
    assert times["question_to_visible_answer"]["median"] == 1000
    assert times["scene_purpose_overlap_ms"]["samples"] == 1
    assert times["scene_purpose_wait_ms"]["samples"] == 1
    assert times["scene_purpose_wait_ms"]["median"] == 36
    assert times["key_to_gateway_send"]["median"] == 520
    assert times["gateway_exchange_ms"]["median"] == 20
    assert times["ack_to_visible_ms"]["median"] == 21
    assert times["changed_read_to_push_ms"]["median"] == 130
    assert times["push_to_final_paint_ms"]["median"] == 40
    assert times["key_to_visible_ack"]["median"] == 561 and times["key_to_verified_room"]["median"] == 950
    assert times["ack_to_changed_read"]["median"] == 240
    path = tmp_path / "private.json"
    path.write_text(json.dumps(b))
    monkeypatch.setattr(sys, "argv", ["report", "--scene-pairs", str(path)])
    main()
    output = capsys.readouterr().out
    assert "private" not in output and "77777" not in output
    assert json.loads(output)["verified_scenes"] == 1


def test_scene_counts_full_overlap_separately_from_unmeasured_overlap():
    a, b = scene_with_question(), scene_with_question(30)
    a["records"][1].update(office_room_timing=dict(scene_request_purpose=200))
    b["records"][1].update(query_count=1, query_read_ms=31, query_model_ms=85, office_room_timing=dict(
        scene_name_model=44, scene_name_resolution=45, scene_request_purpose=144, scene_purpose_overlap_ms=144))
    times = interactive_scenes([a, b])["ms"]
    assert times["scene_request_purpose"]["samples"] == 2
    assert times["scene_purpose_wait_ms"]["samples"] == 1
    assert times["scene_purpose_wait_ms"]["max"] == 0
    for key, value in (("scene_name_model", 44), ("query_read_ms", 31), ("query_model_ms", 85)):
        assert times[key]["samples"] == 1 and times[key]["median"] == value


def test_scene_keeps_name_review_overlap_separate_from_resolution():
    old, fast, partial = [scene_with_question(n) for n in (20, 30, 40)]
    old["records"][1]["office_room_timing"].update(scene_name_model=82, scene_name_resolution=83)
    for item, hidden, resolution in ((fast, 84, 2), (partial, 69, 14)):
        item["records"][1]["office_room_timing"].update(
            scene_name_prepared_ms=84, scene_name_overlap_ms=hidden, scene_name_resolution=resolution)
    ms = interactive_scenes([old, fast, partial])["ms"]
    assert ms["scene_name_resolution"]["samples"] == 3
    assert ms["scene_name_wait_ms"]["samples"] == 2
    assert ms["scene_name_wait_ms"]["median"] == 7.5
    assert ms["scene_name_model"]["samples"] == 1


@pytest.mark.parametrize("values", [
    dict(scene_name_prepared_ms=55),
    dict(scene_name_overlap_ms=0),
    dict(scene_name_prepared_ms=12, scene_name_overlap_ms=16),
    dict(scene_name_prepared_ms=13, scene_name_overlap_ms=0),
    dict(scene_name_prepared_ms=800, scene_name_overlap_ms=800),
    dict(scene_name_prepared_ms=8, scene_name_overlap_ms=7, scene_name_model=1),
])
def test_scene_rejects_inconsistent_early_name_timers(values):
    pair = scene_with_question()
    pair["records"][1]["office_room_timing"].update(scene_name_resolution=11, **values)
    with pytest.raises(ValueError, match="invalid prepared scene name timing"):
        interactive_scenes([pair])


@pytest.mark.parametrize("changes", [
    {"owns_final": False}, {"other_properties_unchanged": False}, {"frame_ack_ms": [590]},
    {"push_ms": [720]}, {"query_answered": False}, {"answer_visible_ms": None},
    {"submitted_question_at_ms": 500}, {"whole_room_metadata": False}, {"progress_ms": True},
    {"office_room_timing": {"scene_request_purpose": 12, "scene_purpose_overlap_ms": 14}},
    {"office_room_timing": {"scene_purpose_overlap_ms": 0}},
    {"office_room_timing": {"scene_request_purpose": 562}},
    {"office_room_timing": {"scene_name_resolution": 36, "scene_name_model": 37}},
    {"query_count": True}, {"query_count": 2}, {"query_model_ms": -1}, {"query_read_ms": False},
])
def test_scene_report_rejects_unverified_or_out_of_order_timing(changes):
    x = scene_with_question()
    x["records"][1].update(changes)
    with pytest.raises(ValueError):
        interactive_scenes([x])
    with pytest.raises(ValueError):
        interactive_scenes([interactive()])



def polling_study():
    rows = []
    for period in (250, 500):
        for reverse in (False, True):
            for i, phase in enumerate([80, 20] if reverse else [20, 80]):
                row = dict(period=period, phase=phase, available=True, slot=i, iteration=reverse,
                           devices=True, actuators=True, labels=True, age=200 if i == 0 else 201, arrival_age=1)
                if reverse and i == 1:
                    row["available"] = False
                    del row["age"]
                rows.append(row)
    return dict(records=rows, complete=True, hardware_writes=0)


def test_only_measured_concurrent_wait_is_a_possible_saving(tmp_path, monkeypatch, capsys):
    x = interactive()
    turn = x["records"][0]
    turn.update(progress_ms=1090, paint_ms=1290)
    turn["office_room_timing"].update(early_join_ms=91)
    for i, payload in enumerate([polling_study(), x]):
        (tmp_path / f"hidden{i}").write_text(json.dumps(payload), encoding="utf8")
    monkeypatch.setattr(sys, "argv", ["report", "--poll-study", str(tmp_path / "hidden0"), str(tmp_path / "hidden1")])
    main()
    output = capsys.readouterr().out
    assert "hidden" not in output and "seq" not in output and "age_ms" in output
    data = json.loads(output)
    assert data["direct_turns"] == 2 and data["measured_under_1s"] == data["no_wait"] == 1
    for result in data["sensitivity_only"]:
        assert result["missing"] == 1 and result["pairs"] == 8 and result["opportunities"] == 4
        assert [p["eligible_samples"] for p in result["if_full_join_wait_removed"]] == [0, 2, 3]
        assert [p["newly_under_1s_pairs"] for p in result["if_full_join_wait_removed"]] == [0, 2, 3]
    turn["office_room_timing"]["early_join_ms"] = 90
    result = polling_comparison([x], polling_study())["sensitivity_only"][0]
    assert all(s["newly_under_1s_pairs"] == 0 for s in result["if_full_join_wait_removed"])
    assert polling_comparison([interactive(scene=True)], polling_study())["direct_turns"] == 1


@pytest.mark.parametrize("fault", ["missing", "duplicate", "reverse", "write", "age", "bool", "nan", "late",
                                   "labels", "actuators", "empty", "sequence", "phase"])
def test_poll_study_rejects_bad_measurements(fault):
    data = polling_study()
    rows = data["records"]
    if fault == "missing":
        rows.pop()
    elif fault == "duplicate":
        rows.append(rows[0])
    elif fault == "reverse":
        rows[2]["phase"] = 20
    elif fault == "write":
        data["hardware_writes"] = 1
    elif fault == "age":
        rows[0]["age"] = -1
    elif fault == "bool":
        rows[0]["age"] = True
    elif fault == "nan":
        rows[0]["age"] = float("nan")
    elif fault == "late":
        rows[3]["age"] = 1
    elif fault == "empty":
        rows.clear()
    elif fault == "sequence":
        rows[0]["iteration"] = 0
    elif fault == "phase":
        rows[1]["phase"] = rows[0]["phase"]
    else:
        rows[1][fault] = False
    with pytest.raises(ValueError):
        polling_comparison([interactive()], data)


def test_read_wait_estimates_keep_visible_result_missing_and_exclude_scene_member():
    pair = local_pair(interactive(scene=True))
    first = pair["records"][0]
    first["office_room_timing"].update(room_read=450, early_join_ms=82)
    first["paint_ms"] = None
    result = read_wait_sensitivity(iter([pair]))
    assert result["measured"] == employee_milestones([pair])["direct"]
    assert result["scene_restores_excluded"] == 1
    for name, delta in [("no_join_wait", 82), ("no_recheck_wait", 35), ("neither_wait", 117)]:
        est = result["sensitivity_only"][name]
        assert est["visible_ack"]["ms"]["median"] == 561 - delta
        assert est["gateway_change"]["ms"]["median"] == 780 - delta
        assert est["visible_result"] == {"missing": 1, "samples": 0, "under_1s": 0}


def test_read_wait_sensitivity_uses_paired_costs_before_sorting_and_keeps_1s_boundary():
    a = local_pair(interactive(10))
    b = local_pair(interactive(20, scene=True))
    first = a["records"][0]
    first.update(progress_ms=1035, paint_ms=1200)
    first["office_room_timing"].update(room_read=400, early_join_ms=250)
    b["records"][0].update(progress_ms=890, paint_ms=970)
    result = read_wait_sensitivity([a, b])
    est = result["sensitivity_only"]
    assert est["no_recheck_wait"]["visible_ack"]["under_1s"] == 2
    assert est["no_join_wait"]["visible_ack"]["under_1s"] == 3
    assert est["neither_wait"]["visible_ack"]["ms"]["median"] == 750
    assert est["neither_wait"]["visible_result"]["ms"]["max"] == 935


def test_read_wait_sensitivity_cli_reuses_local_proof(tmp_path, capsys, monkeypatch):
    a = local_pair(interactive())
    a["private"] = "secret"
    path = tmp_path / "sample.json"
    path.write_text(json.dumps(a), encoding="utf8")
    monkeypatch.setattr(sys, "argv", ["report", "--read-wait-sensitivity", str(path)])
    main()
    out = capsys.readouterr().out
    assert "secret" not in out and json.loads(out) == read_wait_sensitivity([a])
    with pytest.raises(ValueError):
        read_wait_sensitivity([a, a])
    a["traffic"]["off_host"] = 1
    with pytest.raises(ValueError):
        read_wait_sensitivity([a])


def window_pair():
    pair = local_pair(interactive(scene=True))
    direct, scene = pair["records"]
    direct["trace"][-1:] = [[1560, 20], [1830, 30]]
    direct.update(observed=1830, push_ms=[1840], paint_ms=1860, read_paths=[
        dict(cost=20, same=True, parts={"unchanged_ms": 20}),
        dict(cost=30, same=False, probe_ms=10, parts={"reuse_ms": 20}),
    ])
    scene["read_paths"] = [dict(cost=14, same=False, parts={"reuse_ms": 14})]
    return pair


def test_readback_window_separates_clocks_and_keeps_first_confirmation():
    report = readback_window(iter([window_pair()]))
    direct = report["direct"]
    assert direct["turns"] == 1 and direct["confirmed_on_first_read"] == 0
    assert direct["old_read_started_at_least_1s_after_ack"] == 1
    assert direct["old_read_started_at_least_1s_after_enter"] == 1
    assert {k: v["ms"]["median"] for k, v in direct["ms"].items()} == {
        "enter_to_last_old_start": 1540, "ack_to_last_old_start": 1000,
        "ack_to_confirmed_read": 1290, "confirming_read": 30,
        "last_old_read": 20, "gap_between_reads": 240, "last_old_start_to_confirmation": 290,
    }
    scene = report["scene"]
    assert scene["turns"] == scene["confirmed_on_first_read"] == 1
    assert "gap_between_reads" not in scene["ms"]


def test_readback_window_does_not_treat_missing_old_read_as_zero():
    pair = window_pair()
    other = window_pair()
    other["seq"] += 12
    row = other["records"][0]
    row["trace"].pop(-2)
    row["read_paths"].pop(0)
    gap = readback_window([pair, other])["direct"]["ms"]["gap_between_reads"]
    assert (gap["missing"], gap["samples"], gap["ms"]["median"]) == (1, 1, 240)


@pytest.mark.parametrize("change", [
    {"parts": {"unknown_ms": 15}}, {"cost": 29}, {"same": True}, {"parts": {"unchanged_ms": 30}}, {"parts": {}},
    {"parts": {"reuse_ms": 23}}, {"parts": {"reuse_ms": True}}, {"parts": {"reuse_ms": -1}},
])
def test_readback_window_requires_ordered_confirmation(change):
    pair = window_pair()
    pair["records"][0]["read_paths"][-1].update(change)
    with pytest.raises(ValueError):
        readback_window([pair])


def test_readback_window_cli_redacts_messages_and_checks_local_path(tmp_path, monkeypatch, capsys):
    pair = window_pair()
    pair["records"][0]["text"] = "private prompt"
    path = tmp_path / "private.json"
    path.write_text(json.dumps(pair), encoding="utf8")
    monkeypatch.setattr(sys, "argv", ["report", "--readback-window", str(path)])
    main()
    out = capsys.readouterr().out
    assert "private" not in out and json.loads(out) == readback_window([pair])
    with pytest.raises(ValueError):
        readback_window([pair, pair])
    pair["traffic"]["off_host"] = 1
    with pytest.raises(ValueError):
        readback_window([pair])
    pair["traffic"]["off_host"] = 0
    del pair["records"][0]["read_paths"]
    with pytest.raises(ValueError):
        readback_window([pair])


def test_readback_window_accepts_complete_fallback_but_no_probe_in_probe():
    pair = window_pair()
    old, final = pair["records"][0]["read_paths"]
    final["parts"] = {"connect_poll_ms": 6, "topology_ms": 7, "node_ms": 7}
    assert readback_window([pair])["direct"]["turns"] == 1
    old["probe_ms"] = 0
    with pytest.raises(ValueError):
        readback_window([pair])


def cached_pair():
    action = dict(power(), clock=10000, ordered_stream=True, open=True,
                  trace=[[1020, 10], [1100, 40], [1226, 0], [3400, 20]])
    restore = dict(action, clock=15000, open=False)
    pair = capture(action, restore, writes=2)
    pair.update(traffic=dict(http=7, ws=1, off_host=0), listener_ready=True, listener_exit=0,
                collection=dict(complete=True, closed=False, unmatched=0, push=[[13510, True], [18410, False]],
                                rows=[[9900, 9920, False], [12150, 12180, False], [13321, 13350, False],
                                      [13380, 13410, True], [13520, 13540, True],
                                      [17100, 17110, True], [18200, 18202, False], [18510, 18520, False]]))
    return pair


def test_cache_consistency_uses_completed_samples_at_each_checkpoint():
    result = cache_at_confirmation(iter([cached_pair()]))
    assert result["turns"] == 2
    marks = result["checkpoints"]
    assert marks["ack_plus_1s"]["thresholds"][1]["previous_value"] == 2
    # An independent sample returning ten milliseconds later cannot help.
    assert marks["verified_read"]["thresholds"][0] == dict(
        max_age_ms=100, eligible=1, previous_value=1, youngest_previous_ms=79)
    assert marks["verified_read"]["thresholds"][1]["eligible"] == 2
    assert marks["final_paint"]["thresholds"][1]["previous_value"] == 0
    assert marks["final_paint"]["thresholds"][1]["eligible"] == 1


def test_cache_consistency_uses_start_time_and_rejects_ties_and_pre_ack_samples():
    pair = cached_pair()
    rows = pair["collection"]["rows"]
    rows[1] = [11210, 12180, False]  # Already in flight when the ACK arrived.
    rows[2] = [13100, 13390, False]  # Returned recently, but started 300 ms ago.
    rows[3] = [13395, 13410, True]
    rows[6] = [18200, 18400, False]  # Same clock tick as confirmation.
    marks = cache_at_confirmation([pair])["checkpoints"]
    assert marks["ack_plus_1s"]["unavailable"] == 1
    assert marks["verified_read"]["unavailable"] == 1
    assert marks["verified_read"]["thresholds"][1]["eligible"] == 0
    assert marks["verified_read"]["thresholds"][2]["youngest_previous_ms"] == 300


@pytest.mark.parametrize("change", [
    lambda p: p.update(restored=False),
    lambda p: p.update(listener_exit=1),
    lambda p: p["traffic"].update(off_host=1),
    lambda p: p["records"][0].update(ordered_stream=False),
    lambda p: p["records"][1].update(state_verified=False),
    lambda p: p["records"][0].update(open=1),
    lambda p: p["records"][0]["trace"][-1].__setitem__(1, 2175),
    lambda p: p["records"][0]["dom"].update(finalPaint=5000),
    lambda p: p["collection"].update(complete=False),
    lambda p: p["collection"].update(unmatched=1),
    lambda p: p["collection"]["rows"][4].__setitem__(2, False),
    lambda p: p["collection"]["rows"][3].__setitem__(0, 13349),
    lambda p: p["collection"]["rows"][3].__setitem__(2, 1),
    lambda p: p["collection"]["push"][1].__setitem__(1, True),
])
def test_cache_consistency_rejects_invalid_evidence(change):
    pair = cached_pair()
    change(pair)
    with pytest.raises(ValueError):
        cache_at_confirmation([pair])


def test_cache_consistency_cli_only_reports_aggregates(tmp_path, monkeypatch, capsys):
    pair = cached_pair()
    pair["records"][0]["private"] = "SENSITIVE"
    source = tmp_path / "PRIVATE.json"
    source.write_text(json.dumps(pair), encoding="utf8")
    monkeypatch.setattr(sys, "argv", ["report", "--cache-consistency", str(source)])
    main()
    out = capsys.readouterr().out
    assert "PRIVATE" not in out and "SENSITIVE" not in out and json.loads(out) == cache_at_confirmation([pair])
    with pytest.raises(ValueError):
        cache_at_confirmation([pair, pair])
    with pytest.raises(ValueError):
        cache_at_confirmation([])
