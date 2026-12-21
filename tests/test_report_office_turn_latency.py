import json
import sys

import pytest

from scripts.report_office_turn_latency import main, segments, signed_pairs, summarize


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


def test_deadline_counts_the_first_missing_stage_per_chain():
    data = signed_capture()
    first, second = data["records"]
    first["dom"]["provisionalPaint"] = 1000
    report = signed_pairs([data])["delivery_deadline"]
    assert report["under_ms"] == 1000
    assert report["ack_display"] == dict(awaiting_ack=0, awaiting_ack_paint=1, complete=1)
    assert report["verified_display"] == dict(awaiting_ack=0, awaiting_changed_read=2,
                                               awaiting_owner_push=0, awaiting_final_paint=0, complete=0)
    assert report["ack_to_verified_paint_ms"] == {"median": 900.5, "p90": 901}
    assert report["ack_to_changed_read_under_deadline"] == 2
    assert report["ack_to_verified_paint_under_deadline"] == 2
    # Provisional paint needs no state change. Verification needs no provisional paint.
    first["observed"] = first["trace"][-1][0] = 941
    first["ws"]["final_push"] = 1000
    second["ack"] = second["trace"][2][0] = 1000
    second["dom"]["provisionalPaint"] = 1001
    result = signed_pairs([data])["delivery_deadline"]
    assert result["ack_display"] == dict(awaiting_ack=1, awaiting_ack_paint=1, complete=0)
    assert result["verified_display"] == dict(awaiting_ack=1, awaiting_changed_read=0,
                                               awaiting_owner_push=1, awaiting_final_paint=0, complete=0)


def test_deadline_uses_paint_not_push_and_measures_post_ack_per_turn():
    data = signed_capture()
    first, second = data["records"]
    second["trace"].pop(3)
    for row in (first, second):
        row["observed"] = row["trace"][-1][0] = 900
        row["ws"]["final_push"] = 950
    first["dom"]["finalPaint"] = 999
    second["dom"]["finalPaint"] = 1000
    result = signed_pairs([data])["delivery_deadline"]
    assert result["verified_display"] == dict(awaiting_ack=0, awaiting_changed_read=0,
                                               awaiting_owner_push=0, awaiting_final_paint=1, complete=1)
    second["observed"] = second["trace"][-1][0] = 1800
    second["ws"]["final_push"] = second["dom"]["finalPaint"] = 1800
    result = signed_pairs([data])["delivery_deadline"]
    assert result["ack_to_changed_read_under_deadline"] == 1
    assert result["ack_to_verified_paint_under_deadline"] == 1


def test_first_gateway_status_must_paint_and_can_be_later_than_the_provisional_answer():
    data = signed_capture()
    first, second = data["records"]
    first["dom"].update(ack=804, ackPaint=823, provisionalPaint=1005)
    first["ws"]["power_ack"] = 805
    second["dom"].update(ack=819, ackPaint=925)
    second["ws"]["power_ack"] = 814
    result = signed_pairs([data])
    budget = result["delivery_deadline"]
    assert budget["ack_display"]["complete"] == 2
    assert budget["provisional_display"]["complete"] == budget["earlier_status_paints"] == 1
    assert budget["verified_display"]["complete"] == 0
    assert result["ms"]["key_to_first_ack_paint"] == {"median": 838, "p90": 853}
    assert result["ms"]["ack_to_first_ack_paint"] == {"median": 38.5, "p90": 53}
    del first["dom"]["ackPaint"]
    assert signed_pairs([data])["delivery_deadline"]["ack_display"]["complete"] == 1


@pytest.mark.parametrize(("frame", "field", "value"), [
    ("dom", "ack", 798), ("dom", "ackPaint", False), ("dom", "ackPaint", 803),
    ("dom", "ackPaint", 1701), ("ws", "power_ack", 825), ("ws", "power_ack", 798),
])
def test_no_credit_for_an_unanchored_or_inconsistent_status(frame, field, value):
    data = signed_capture()
    row = data["records"][0]
    row["dom"].update(ack=804, ackPaint=823)
    row["ws"]["power_ack"] = 805
    row[frame][field] = value
    with pytest.raises(ValueError):
        signed_pairs([data])


def displayed_pair():
    data = signed_capture()
    data["refresh"] = dict(clockCleared=True, paired=True)
    for row in data["records"]:
        row.update(
            timing_line=dict(count=1, visible=True, match=True, transcript=False, ms=[53, 170, 802]),
            scope=[["execution.state", True, True, True, True], ["turn.started", True, True, True, False],
                   ["custom", True, True, True, False], ["custom", True, True, True, False]],
            edge={"execution.state": 56, "state_read": 173, "power_ack": 804},
        )
    return data


def test_device_timing_checks_displayed_intervals_without_imputing_legacy_turns():
    capture = displayed_pair()
    older = signed_capture()
    for row in older["records"]:
        row["clock"] -= 5000
    line = signed_pairs([older, capture])["device_timing_line"]
    assert line["timed_turns"] == line["untimed_turns"] == 2
    assert line["ms"]["client_to_accepted"]["median"] == 53
    assert line["ms"]["client_to_first_read"]["median"] == 170
    assert line["ms"]["client_to_ack_notice"]["median"] == 802
    assert line["ms"]["max_abs_enter_frame_difference"]["median"] == 3
    assert line["ms"]["max_abs_interval_difference"]["median"] == 1
    assert signed_pairs([older])["device_timing_line"]["ms"] is None
    assert "never export" not in json.dumps(line)


@pytest.mark.parametrize("change", [
    lambda r: r.update(timing_line_error="read failed"),
    lambda r: r.pop("timing_line"),
    lambda r: r["timing_line"].update(ms=[False, 0, 2]),
    lambda r: r["timing_line"].update(ms=[53, 26, 800]),
    lambda r: r["timing_line"].update(ms=[55, 95]),
    lambda r: r["timing_line"].update(visible=False),
    lambda r: r["timing_line"].update(count=2),
    lambda r: r["timing_line"].update(transcript=True),
    lambda r: r["timing_line"].update(match=False),
    lambda r: r["edge"].update(power_ack=798),
    lambda r: r["edge"].update(state_read=55),
    lambda r: r["scope"][2].__setitem__(3, False),
    lambda r: r["scope"].pop(0),
    lambda r: r["scope"].append(r["scope"][-1]),
])
def test_device_timing_rejects_stale_ambiguous_or_partial_evidence(change):
    data = displayed_pair()
    change(data["records"][0])
    with pytest.raises(ValueError):
        signed_pairs([data])


@pytest.mark.parametrize("key", ["clockCleared", "paired"])
def test_device_timing_requires_refresh_to_clear_clock_and_keep_receipts(key):
    data = displayed_pair()
    data["refresh"][key] = False
    with pytest.raises(ValueError):
        signed_pairs([data])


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


def test_ack_only_uses_real_exchange_and_an_exclusive_deadline():
    pair = signed_control_pair()
    first, second = pair["records"]
    # The second turn sends exactly as early. Its reply arrives one ms later.
    second["metrics"]["control_to_ack"] += 1
    result = signed_pairs([pair], ack_only=True)
    assert result["under"]["turns"] == result["at_or_above"]["turns"] == 1
    assert result["under"]["ms"]["key_to_ack"]["median"] == 799
    assert result["at_or_above"]["ms"]["key_to_ack"]["median"] == 800
    assert result["already_late_before_send"] == 0
    assert result["at_or_above"]["ms"]["key_to_send"]["median"] == 770
    assert result["under"]["ms"]["control_before_or_after_exchange"]["median"] == 140
    assert result["under"]["ms"]["ack_minus_models_and_control"]["median"] == 178
    assert result["single_stage_estimates"]["write_round_trip"] == {
        "reference_ms": 29, "estimated_extra_under_deadline": 1,
    }
    assert result["single_stage_estimates"]["model_requests"]["estimated_extra_under_deadline"] == 0
    assert "never export a turn" not in json.dumps(result)


def test_ack_report_respects_the_parallel_room_read_and_late_send():
    pair = signed_control_pair()
    first, second = pair["records"]
    second.update(send=800, ack=820)
    second["trace"][2][0] = 820
    second["metrics"].update(room_read=238, scene_catalog=240)
    result = signed_pairs([pair], ack_only=True)
    assert result["already_late_before_send"] == 1
    assert result["single_stage_estimates"]["scene_request"]["estimated_extra_under_deadline"] == 0
    # Proportional shortening saves ~26 ms on the second request and
    # only 2 ms on the first. This can cover 20 ms of excess but not 30.
    assert result["single_stage_estimates"]["model_requests"]["estimated_extra_under_deadline"] == 1
    second["ack"] = second["trace"][2][0] = 830
    result = signed_pairs([pair], ack_only=True)
    assert result["single_stage_estimates"]["model_requests"]["estimated_extra_under_deadline"] == 0
    assert result["single_stage_estimates"]["write_round_trip"]["estimated_extra_under_deadline"] == 0
    second["metrics"]["room_read"] = 104
    assert signed_pairs([pair], ack_only=True)["single_stage_estimates"]["model_requests"] == {
        "reference_ms": 452, "estimated_extra_under_deadline": 1,
    }


def test_ack_budget_legacy_pair_never_infers_missing_paint(tmp_path, monkeypatch, capsys):
    pair = signed_control_pair()
    first, second = pair["records"]
    del first["dom"]["receiptPaint"]
    with pytest.raises(KeyError):
        signed_pairs([pair])
    path = tmp_path / "private.json"
    path.write_text(json.dumps(pair))
    monkeypatch.setattr(sys, "argv", ["report", "--ack-budget", str(path)])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["under"]["turns"] == 1 and "key_to_receipt" not in report["under"]["ms"]
    with pytest.raises(ValueError):
        signed_pairs([pair, pair], ack_only=True)
    first["dom"]["receiptPaint"] = False
    with pytest.raises(ValueError):
        signed_pairs([pair], ack_only=True)


@pytest.mark.parametrize("change", [
    lambda pair: pair.update(restored=False),
    lambda pair: pair["records"][0].pop("metrics"),
    lambda pair: pair["records"][1].update(state_verified=False),
    lambda pair: pair["records"][0]["trace"][2].__setitem__(0, 0),
    lambda pair: pair["records"][1].update(correlated_id=False),
    lambda pair: pair["records"][0]["dom"].update(failed=True),
])
def test_ack_budget_needs_complete_verified_control_evidence(change):
    pair = signed_control_pair()
    change(pair)
    with pytest.raises(ValueError):
        signed_pairs([pair], ack_only=True)


def test_ack_budget_no_surrogate_fast_group():
    pair = signed_control_pair()
    first = pair["records"][0]
    first["ack"] = first["trace"][2][0] = 810
    result = signed_pairs([pair], ack_only=True)
    assert result["under"] == {"turns": 0, "ms": None, "room_read_no_longer_than_scene": 0}
    assert result["single_stage_estimates"] is None
