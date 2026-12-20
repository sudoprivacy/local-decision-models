import json

import pytest

from scripts.report_office_query_overlap import summarize


def batch():
    row = dict(inventory=True, sent=True, entry_ms=220, text="omit input",
               dom=dict(painted=370, finalPaint=1020, failed=False, visible="visible",
                        visibleEnd="visible", cleared=True),
               metrics=dict(before_room_read=45, room_read_to_decision_ms=680, room_read=70,
                            scene_catalog_inference_ms=100, room_model_inference_ms=690, scene_catalog=120,
                            room_model=600, early_overlap_ms=50, early_join_ms=70, early_read_notice_ms=20))
    return dict(records=[row], hardware_writes=0, phase="done", closed=True,
                traffic=dict(http=2, ws=1, off_host=0))


def page_trial():
    result = batch()
    result.update(removed=True, records=[])
    for i in range(8):
        row = batch()["records"][0]
        row.update(advanced=i in (1, 2, 5, 6), inventory=2 <= i <= 5)
        if row["advanced"]:
            row["metrics"]["before_history"] = 1
        row["dom"]["finalPaint"] += [110, 0, 0, 10, 20, 0, 60, 10][i]
        result["records"].append(row)
    return result


def test_balanced_dashboard_pairs():
    from scripts.report_office_query_overlap import dashboard_pairs

    report = dashboard_pairs(page_trial())
    assert report["metrics"]["final"] == dict(reference_ms=1035, trial_ms=1020, median_saved_ms=15,
                                               worst_saved_ms=-50, faster=3)
    assert report["trial_progress_under_200"] == report["trial_final_under_1000"] == 0
    assert "omit input" not in json.dumps(report)


def test_advice_ablation_keeps_all_turns_even_when_unused():
    from scripts.report_office_query_overlap import dashboard_pairs

    data = page_trial()
    for row in data["records"]:
        row["metrics"]["before_history"] = 1
    assert dashboard_pairs(data, compare_advice=True)["advice_hits"] == 0
    data["records"][2]["metrics"] = dict(early_advice()["records"][0]["metrics"], before_history=1)
    assert dashboard_pairs(data, compare_advice=True)["advice_hits"] == 1
    with pytest.raises(ValueError):
        dashboard_pairs(data)


def test_paired_trial_requires_both_client_modes_and_preserves_fallbacks():
    from scripts.report_office_query_overlap import dashboard_pairs

    data = page_trial()
    for row in data["records"]:
        row["verified_mode"] = "paired-v1" if row["advanced"] else "overlap-v1"
        row["metrics"] = dict(early_advice()["records"][0]["metrics"], before_history=1,
                              score_context_ms=7, score_context_hidden_ms=5, after_scene_ms=2)
    data["records"][2]["metrics"] = dict(batch()["records"][0]["metrics"], before_history=1)
    report = dashboard_pairs(data, compare_paired=True)
    assert report["paired_mode_requests"] == 4
    assert report["context_by_mode"] == {"overlap-v1": 4, "paired-v1": 3}
    assert report["context_hits"] == 7 and report["pairs"] == 4
    for options in (dict(compare_context=True), dict(compare_live=True, compare_paired=True)):
        with pytest.raises(ValueError):
            dashboard_pairs(data, **options)
    for bad_mode in ("paired-v1", "live-v1", None):
        data["records"][0]["verified_mode"] = bad_mode
        with pytest.raises(ValueError, match="unverified client"):
            dashboard_pairs(data, compare_paired=True)


def test_context_trial_keeps_fallbacks_and_checks_history_boundaries():
    from scripts.report_office_query_overlap import dashboard_pairs

    data = page_trial()
    for row in data["records"]:
        row["advanced"] = not row["advanced"]
        row["metrics"]["before_history"] = 1
    row = data["records"][1]
    del row["metrics"]["early_read_notice_ms"]
    row["metrics"].update(graph_read_lead_ms=80, live_read_lag_ms=3)
    timing = data["records"][0]["metrics"] = dict(early_advice()["records"][0]["metrics"], before_history=1)
    timing.update(score_context_ms=7, score_context_hidden_ms=5, after_scene_ms=2)
    report = dashboard_pairs(data, compare_context=True, reversed_order=True)
    assert report["pairs"] == 4 and report["live_hits"] == report["context_hits"] == 1
    assert report["context_median_ms"] == dict(total=7, hidden=5, after_scene=2)
    for changes in (dict(score_context_hidden_ms=8), dict(after_scene_ms=0), dict(score_context_ms=True)):
        before = timing.copy()
        timing.update(changes)
        with pytest.raises(ValueError):
            dashboard_pairs(data, compare_context=True, reversed_order=True)
        timing.update(before)
    del timing["advice_overlap_ms"]
    with pytest.raises(ValueError):
        dashboard_pairs(data, compare_context=True, reversed_order=True)


def test_live_counts_only_verified_announcements_and_keeps_fallbacks():
    from scripts.report_office_query_overlap import dashboard_pairs

    data = page_trial()
    for row in data["records"]:
        row["metrics"]["before_history"] = 1
    for i in (1, 2, 6):
        row = data["records"][i]
        del row["metrics"]["early_read_notice_ms"]
        row["metrics"].update(graph_read_lead_ms=80, live_read_lag_ms=i)
        row["dom"]["painted"] = 190
    report = dashboard_pairs(data, compare_live=True)
    assert report["live_hits"] == 3 and report["live_lag_median_ms"] == 2
    assert report["trial_progress_under_200"] == report["metrics"]["progress"]["faster"] == 3
    assert report["metrics"]["progress"]["worst_saved_ms"] == 0
    with pytest.raises(ValueError):
        dashboard_pairs(data, compare_advice=True)
    with pytest.raises(ValueError):
        dashboard_pairs(data, compare_advice=True, compare_live=True)
    data["records"][0]["metrics"] = data["records"][1]["metrics"].copy()
    with pytest.raises(ValueError):
        dashboard_pairs(data, compare_live=True)


def test_mirrored_live_pairs_require_explicit_order_and_measure_late_reads():
    from scripts.report_office_query_overlap import dashboard_pairs

    data = page_trial()
    for row in data["records"]:
        row["advanced"] = not row["advanced"]
        timing = row["metrics"]
        timing["before_history"] = 1
        if row["advanced"]:
            del timing["early_read_notice_ms"]
            timing.update(graph_read_lead_ms=80, live_read_lag_ms=3, live_after_hook=1)
            row["dom"]["painted"] = 180
    report = dashboard_pairs(data, compare_live=True, reversed_order=True)
    assert report["live_hits"] == report["live_after_hook"] == 4
    assert report["metrics"]["progress"]["median_saved_ms"] == 190
    with pytest.raises(ValueError):
        dashboard_pairs(data, compare_live=True)
    with pytest.raises(ValueError):
        dashboard_pairs(data, reversed_order=True)
    data["records"][0]["metrics"]["live_after_hook"] = True
    with pytest.raises(ValueError):
        summarize([data])
    del data["records"][0]["metrics"]["live_read_lag_ms"]
    with pytest.raises(ValueError):
        summarize([data])


@pytest.mark.parametrize("override", [dict(live_read_lag_ms=-1), dict(live_read_lag_ms=71),
                                      dict(live_read_lag_ms=False), dict(before_history=True),
                                      dict(before_history=0), dict(graph_read_lead_ms=200)])
def test_require_read_duration_and_lag_to_fit_before_announcement(override):
    data = batch()
    timing = data["records"][0]["metrics"]
    timing.update(before_history=1, live_read_lag_ms=3)
    with pytest.raises(ValueError):
        summarize([data])
    del timing["early_read_notice_ms"]
    timing.update(graph_read_lead_ms=80)
    timing.update(override)
    with pytest.raises(ValueError):
        summarize([data])


@pytest.mark.parametrize("fault", ["closed", "removed", "order", "count", "unused", "flag", "extra", "pair"])
def test_ignore_unverified_or_unbalanced_experiment(fault):
    from scripts.report_office_query_overlap import dashboard_pairs

    data = page_trial()
    rows = data["records"]
    if fault in {"closed", "removed"}:
        data[fault] = False
    elif fault == "order":
        rows[0], rows[1] = rows[1], rows[0]
    elif fault == "count":
        rows.pop()
    elif fault == "unused":
        rows[1]["metrics"]["before_history"] = 0
    elif fault == "flag":
        rows[1]["metrics"]["before_history"] = True
    elif fault == "extra":
        rows[0]["metrics"]["before_history"] = 1
    else:
        rows[3]["inventory"] = False
    with pytest.raises(ValueError):
        dashboard_pairs(data)


def test_inference_may_exceed_remaining_decision_wait():
    result = summarize([batch()])
    m = result["overall"]["median_ms"]
    assert m["inference"] == m["catalog_inference"] + m["room_inference"] == 690
    assert m["decision_wait"] == 680
    assert m["entry"] + m["setup"] + m["decision_wait"] + m["decision_to_paint"] == m["final"] == 1020
    assert result["notice_turns"] == result["early_turns"] == 1
    assert "omit input" not in json.dumps(result)


def early_advice():
    capture = batch()
    metrics = capture["records"][0]["metrics"]
    del metrics["early_read_notice_ms"]
    metrics.update(early_overlap_ms=125, early_join_ms=2, entry_read_notice_ms=1,
                   advice_overlap_ms=90, room_read_to_decision_ms=511)
    return capture


def test_room_tail_and_scene_are_counted_once_when_room_advice_is_early():
    from scripts.report_office_query_overlap import decision_spans, exposed_call_overhead

    early = early_advice()
    row = decision_spans(early["records"][0])
    assert row["advice_overlap"] == 90
    assert exposed_call_overhead(row, joined=True) == dict(catalog_other=0, room_other=10)
    assert row["entry"] + row["setup"] + row["decision_wait"] + row["decision_to_paint"] == 1020
    assert summarize([early, batch()])["overall"]["median_ms"]["advice_overlap"] == 45


def test_overlap_window_uses_only_covered_turns_and_does_not_infer_gpu_start():
    old, busy, rounded, ready = batch(), batch(), batch(), early_advice()
    for key in ("early_overlap_ms", "early_join_ms", "early_read_notice_ms"):
        del old["records"][0]["metrics"][key]
    old["records"][0]["metrics"].update(room_read_to_decision_ms=720)
    assert "early_window" not in summarize([old])
    rounded["records"][0]["metrics"].update(early_overlap_ms=119)
    assert summarize([old, busy, rounded, ready])["early_window"] == dict(
        count=3, median_start_upper_bound_ms=146,
        still_waiting_for_input=1, room_call_overlap_observed=1,
    )


@pytest.mark.parametrize("changes", [
    dict(early_overlap_ms=110), dict(early_read_notice_ms=4), dict(advice_overlap_ms=True),
    dict(advice_overlap_ms=-1), dict(advice_overlap_ms=141), dict(room_read_to_decision_ms=509),
])
def test_invalid_advice_offsets_cannot_explain_a_shorter_decision(changes):
    capture = early_advice()
    capture["records"][0]["metrics"].update(changes)
    with pytest.raises(ValueError):
        summarize([capture])


def test_completed_read_can_paint_while_claim_is_being_saved():
    capture = batch()
    row = capture["records"][0]
    row["dom"]["painted"] = 245
    with pytest.raises(ValueError):
        summarize([capture])
    row["metrics"].pop("early_read_notice_ms")
    row["metrics"]["entry_read_notice_ms"] = 5
    result = summarize([capture, batch()])
    assert result["notice_turns"] == 2
    assert result["entry_notices"] == dict(count=1, median_before_setup_complete_ms=40,
                                           painted_before_setup_complete=1)
    assert result["overall"]["median_ms"]["final"] == 1020


@pytest.mark.parametrize("value", [None, 46, 26, -1, False, "duplicate", "missing"])
def test_entry_notice_requires_verified_clock_and_single_path(value):
    capture = batch()
    row = capture["records"][0]
    row["dom"]["painted"] = 245
    if value != "duplicate":
        row["metrics"].pop("early_read_notice_ms")
    if value == "missing":
        del row["metrics"]["early_overlap_ms"], row["metrics"]["early_join_ms"]
    row["metrics"]["entry_read_notice_ms"] = 5 if isinstance(value, str) else value
    with pytest.raises(ValueError):
        summarize([capture])


def test_pre_overlap_release_and_no_notice():
    old, interim = batch(), batch()
    for b in old, interim:
        b["records"][0]["metrics"].pop("early_read_notice_ms")
    a = old["records"][0]
    a["inventory"] = False
    for key in "early_overlap_ms", "early_join_ms":
        del a["metrics"][key]
    a["metrics"]["room_read_to_decision_ms"] = 730
    a["dom"]["finalPaint"] = 999
    result = summarize([old, interim])
    assert result["notice_turns"] == 0
    assert result["early_turns"] == result["overall"]["under_one_second"] == 1
    assert result["status"]["fastest_ms"] == 999
    assert result["inventory"]["fastest_ms"] == 1020


def test_graph_notice_can_precede_plugin_entry_only_with_a_verified_read():
    capture = batch()
    row = capture["records"][0]
    row["dom"]["painted"] = 185
    timing = row["metrics"]
    del timing["early_read_notice_ms"]
    timing.update(early_overlap_ms=180, early_join_ms=0, graph_read_lead_ms=80)
    result = summarize([capture, batch()])
    assert result["graph_notices"] == dict(count=1, median_lead_ms=80, painted_before_entry=1)
    assert result["notice_turns"] == 2
    assert result["overall"]["median_ms"]["final"] == 1020
    for change in (dict(graph_read_lead_ms=34), dict(graph_read_lead_ms=151), dict(graph_read_lead_ms=True),
                   dict(entry_read_notice_ms=0), dict(early_read_notice_ms=0), dict(room_read=145)):
        row["metrics"] = {**timing, **change}
        with pytest.raises(ValueError):
            summarize([capture])


@pytest.mark.parametrize("bad", [dict(early_read_notice_ms=71), dict(early_overlap_ms=0),
                                 dict(early_join_ms=-1), dict(room_read_to_decision_ms=800),
                                 dict(room_model_inference_ms=730), dict(early_overlap_ms=300)])
def test_reject_bad_spans(bad):
    capture = batch()
    capture["records"][0]["metrics"].update(bad)
    with pytest.raises(ValueError):
        summarize([capture])


@pytest.mark.parametrize("field,value", [("hardware_writes", 1), ("phase", "running"), ("closed", False)])
def test_require_completed_read_only_batches(field, value):
    b = batch()
    b[field] = value
    with pytest.raises(ValueError):
        summarize([b])


def with_frames():
    capture = batch()
    row = capture["records"][0]
    row.update(edge=dict(user_turn=2, token=970), ws=dict(user_turn=48, token=1044))
    row["dom"]["answer"] = 995
    row["metrics"]["total_ms"] = 735
    return capture


def test_delivery_separates_browser_frame_from_driver_and_paint():
    result = summarize([batch(), with_frames()])
    delivery = result["browser_delivery"]
    assert delivery == dict(count=1, unobserved=1, median_ms=dict(
        enter_to_send=2, send_to_entry=218, decision_to_return=10, return_to_frame=15,
        frame_to_answer=25, answer_to_paint=25, frame_to_paint=50))
    m = delivery["median_ms"]
    assert m["decision_to_return"] + m["return_to_frame"] + m["frame_to_paint"] == 75
    assert "browser_delivery" not in summarize([batch()])


@pytest.mark.parametrize("section,key,value", [
    ("edge", "user_turn", 221), ("metrics", "total_ms", 724), ("edge", "token", 954),
    ("edge", "token", 996), ("dom", "answer", 1021), ("edge", "user_turn", True),
])
def test_delivery_refuses_inverted_or_non_integer_times(section, key, value):
    capture = with_frames()
    capture["records"][0][section][key] = value
    with pytest.raises(ValueError):
        summarize([capture])


def test_missing_frame_cannot_fall_back_to_test_driver():
    capture = with_frames()
    del capture["records"][0]["edge"]["token"]
    with pytest.raises(KeyError):
        summarize([capture])


def test_remove_call_overhead_per_turn_without_double_counting_catalog():
    a, b = batch(), batch()
    # The first call overlaps 50 ms of setup. Subtracting total inference
    # from the remaining wait would incorrectly produce a negative duration.
    row = b["records"][0]
    row["inventory"] = False
    row["metrics"].update(room_model=610, room_read_to_decision_ms=690)
    row["dom"]["finalPaint"] = 1040
    report = summarize([a, b])
    assert report["inventory"]["optimistic_without_call_overhead"] == dict(
        count=1, removed_median_ms=30, render_median_ms=990, render_under_1s=1)
    assert report["status"]["optimistic_without_call_overhead"]["render_under_1s"] == 0
    assert report["overall"]["optimistic_without_call_overhead"] == dict(
        count=2, removed_median_ms=35, render_median_ms=995, render_under_1s=1)


def test_service_samples_do_not_treat_browser_loopback_as_route_proof():
    local, remote, unknown = batch(), batch(), batch()
    local["records"][0]["sample"] = dict(samples=5, gap=39, links=dict(
        web_loop_model=3, model_link_ssh=5, state_private=2, control_loop_peer=1, web_other=0))
    remote["records"][0]["sample"] = dict(samples=4, gap=42, links=dict(
        web_private=1, model_link_ssh=3, model_other=1))
    unknown["records"][0]["sample"] = dict(samples=2, gap=30, links={"do not echo endpoint": 1})
    report = summarize([local, remote, unknown, batch()])
    assert report["network"]["browser_off_host"] == 0
    assert report["service_link_turns"] == dict(
        sampled=3, unobserved=1, model_link_ssh_all_samples=1, web_non_loopback=1, state_private=1, unexpected=2)
    assert "do not echo" not in json.dumps(report)


def test_absent_sampling_is_not_a_successful_local_route_check():
    report = summarize([batch()])["service_link_turns"]
    assert report["sampled"] == report["model_link_ssh_all_samples"] == 0
    assert report["unobserved"] == 1


@pytest.mark.parametrize(("wait", "saved"), [(0, 10), (3, 13), (20, 30), (70, 30)])
def test_finished_or_partially_hidden_catalog_cannot_save_more_than_the_join(wait, saved):
    capture = batch()
    metrics = capture["records"][0]["metrics"]
    metrics.pop("early_read_notice_ms")
    metrics.update(early_join_ms=wait, early_overlap_ms=120 - wait)
    report = summarize([capture])
    assert report["optimistic_without_exposed_call_overhead"] == dict(
        count=1, removed_median_ms=saved, render_median_ms=1020 - saved,
        render_under_1s=int(1020 - saved < 1000))
    assert report["overall"]["optimistic_without_call_overhead"]["removed_median_ms"] == 30


def test_join_estimate_omits_uncaptured_and_legacy_rows_in_mixed_reports():
    old, fast = batch(), batch()
    metrics = old["records"][0]["metrics"]
    for key in ("early_join_ms", "early_overlap_ms", "early_read_notice_ms"):
        del metrics[key]
    metrics["room_read_to_decision_ms"] = 720
    key = "optimistic_without_exposed_call_overhead"
    assert key not in summarize([old])
    assert summarize([old, fast])[key]["count"] == 1


def test_serial_join_and_room_must_fit_in_decision_wait_with_rounding():
    capture = batch()
    metrics = capture["records"][0]["metrics"]
    metrics["early_join_ms"] = 81
    summarize([capture])
    metrics["early_join_ms"] = 82
    with pytest.raises(ValueError, match="join"):
        summarize([capture])


def test_progress_uses_browser_clock_and_separates_untyped_custom_frames():
    a, b = with_frames(), with_frames()
    for sample in (a, b):
        row = sample["records"][0]
        row["dom"]["progress"] = 350
        row["edge"]["custom"] = 320
        row["ws"]["custom"] = 399
    b["records"][0]["edge"]["state_read"] = 349
    report = summarize([a, b, batch()])
    assert report["custom_to_progress"] == dict(count=1, unobserved=2, median_ms=dict(
        frame_to_text=30, text_to_paint=20, frame_to_paint=50))
    assert report["state_read_to_progress"] == dict(count=1, unobserved=2, median_ms=dict(
        frame_to_text=1, text_to_paint=20, frame_to_paint=21))
    assert "custom_to_progress" not in summarize([with_frames()])


@pytest.mark.parametrize("key,value", [
    ("custom", 1), ("custom", 351), ("custom", True), ("progress", 371), ("progress", -1),
])
def test_progress_rejects_inconsistent_or_invalid_times(key, value):
    capture = with_frames()
    row = capture["records"][0]
    row["dom"]["progress"] = 350
    row["edge"]["custom"] = 349
    row["edge" if key == "custom" else "dom"][key] = value
    with pytest.raises(ValueError):
        summarize([capture])


def with_receipt():
    capture = batch()
    row = capture["records"][0]
    row.update(correlated_id=True, scope=[["execution.state", True, True, True, True]],
               edge={"user_turn": 4, "execution.state": 80, "token": 980, "custom": 320})
    row["metrics"]["total_ms"] = 740
    row["dom"].update(receipt=85, receiptPaint=100, progress=335, answer=995)
    return capture


def test_queue_receipt_counts_independently_of_first_device_progress():
    later = with_receipt()
    later["records"][0]["dom"]["receiptPaint"] = 200
    stats = summarize([batch(), with_receipt(), later])
    receipt = stats["admission"]
    assert receipt["count"] == 2 and receipt["unobserved"] == receipt["below_200_ms"] == 1
    assert receipt["median_ms"] == dict(enter_to_queue_frame=80, frame_to_paint=70,
                                        enter_to_receipt=150, receipt_to_device_progress=220)
    assert stats["overall"]["median_ms"]["progress"] == 370
    assert "admission" not in summarize([batch()])


@pytest.mark.parametrize("invalid", ["sent", "thread", "id", "matched", "queue", "extra", "early", "late"])
def test_mismatched_admission_receipt_is_rejected(invalid):
    capture = with_receipt()
    row = capture["records"][0]
    if invalid == "sent":
        row["correlated_id"] = False
    elif invalid == "extra":
        row["scope"] *= 2
    elif invalid in ("early", "late"):
        row["dom"]["receiptPaint"] = 70 if invalid == "early" else 350
    else:
        row["scope"][0][["event", "thread", "id", "matched", "queue"].index(invalid)] = 1
    with pytest.raises(ValueError):
        summarize([capture])
