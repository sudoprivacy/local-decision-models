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


@pytest.mark.parametrize("initial", [False, True])
def test_poll_cost_uses_actual_start_and_stops_at_first_power_change(initial):
    rows = trace(initial)[:3]
    rows.extend([
        dict(event="read", power=initial, elapsed_ms=400, read_ms=180),
        dict(event="read", power=not initial, elapsed_ms=650, read_ms=30),
        dict(event="read", power=initial, elapsed_ms=1200, read_ms=70),
    ])
    data = summarize([json.dumps(rows)])
    assert data["post_ack_read_ms"]["n"] == 3
    assert data["both_pre_write_reads_ms"]["median"] == 40
    costs = data["through_first_change_or_last_poll"]
    assert costs["read_ms_per_write"]["median"] == 210
    assert costs["other_ms_per_write"]["median"] == 320
    assert [row for row in costs["by_poll_start_after_ack"] if row["reads"]] == [
        {"start_ms": 50, "reads": 1, "first_new_power": 0, "busy_ms": 180},
        {"start_ms": 375, "reads": 1, "first_new_power": 1, "busy_ms": 30},
    ]


def test_poll_cost_keeps_unchanged_and_omits_missing_and_rejected_readbacks():
    rows = trace(change_at=None)
    rows[3].update(elapsed_ms=139)  # 1 ms rounding overlap with the ACK
    rows[4].update(elapsed_ms=315)  # start exactly on the 175 ms boundary
    invalid = trace()
    invalid[2]["ack"] = False
    data = summarize(map(json.dumps, (rows, rows[:3], invalid)))
    costs = data["through_first_change_or_last_poll"]
    assert costs["read_ms_per_write"] == {"n": 1, "median": 40, "p90": 40}
    assert costs["other_ms_per_write"]["median"] == 155
    assert [w["start_ms"] for w in costs["by_poll_start_after_ack"] if w["reads"]] == [0, 175]
    assert sum(w["first_new_power"] for w in costs["by_poll_start_after_ack"]) == 0
    assert data["both_pre_write_reads_ms"]["n"] == 2


def signed_trace():
    rows = trace()
    rows[0] = dict(event="signed_baseline", power=False, elapsed_ms=30, verify_ms=2)
    rows[1]["read_ms"] = 37
    return rows


def test_mixed_sources_pair_read_costs_only_within_the_same_turn():
    signed = signed_trace()
    signed[3].update(elapsed_ms=405, read_ms=35, power=True)
    data = summarize(map(json.dumps, [signed, trace()]))
    assert data["acknowledged"] == 2
    assert data["baseline_verify_ms"] == {"n": 1, "median": 2, "p90": 2}
    assert data["initial_read_ms"]["n"] == 1
    assert data["pre_send_recheck_ms"]["n"] == 2
    assert data["both_pre_write_reads_ms"]["median"] == 40
    costs = data["through_first_change_or_last_poll"]
    groups = costs["by_initial_source"]
    assert [w for w in groups["signed_baseline"] if w["reads"]] == [
        {"start_ms": 175, "reads": 1, "first_new_power": 1, "busy_ms": 35}
    ]
    assert sum(w["reads"] for w in groups["live_initial"]) == 3
    for i, w in enumerate(costs["by_poll_start_after_ack"]):
        for name in ("reads", "busy_ms", "first_new_power"):
            assert w[name] == sum(group[i][name] for group in groups.values())


@pytest.mark.parametrize("patch", [
    {"read_ms": 0}, {"verify_ms": None}, {"verify_ms": -1}, {"verify_ms": True},
    {"verify_ms": 40}, {"power": True}, {"power": 0},
])
def test_invalid_baseline_is_not_a_live_read(patch):
    bad = signed_trace()
    bad[0].update(patch)
    data = summarize(map(json.dumps, [bad, signed_trace()[:3]]))
    assert data["excluded"] == data["acknowledged"] == data["no_power_change_observed"] == 1
    assert data["initial_read_ms"] is data["both_pre_write_reads_ms"] is None
    assert data["baseline_verify_ms"]["n"] == 1
    assert data["pre_send_recheck_ms"]["median"] == 37
    assert data["post_ack_read_ms"] is None


def test_change_costs_match_each_turn_and_keep_censored_requests_visible():
    fast = signed_trace()
    fast[3].update(elapsed_ms=400, read_ms=35, power=True)
    slow = signed_trace()
    slow[1].update(read_ms=10)
    unchanged = signed_trace()[:5]
    rows = [trace(), fast, slow, unchanged, unchanged[:3]]
    result = summarize(map(json.dumps, rows))["first_change_costs_by_source"]
    assert result["live_initial"]["acknowledged"] == 1
    assert result["live_initial"]["no_power_change_observed"] == 0
    assert result["live_initial"]["poll_ms"]["median"] == 60
    signed = result["signed_baseline"]
    assert signed["acknowledged"] == 4
    assert signed["no_power_change_observed"] == 2
    assert signed["pre_send_recheck_ms"] == {"n": 2, "median": 23.5, "p90": 37}
    assert signed["gateway_exchange_ms"]["median"] == 17
    assert signed["field_start_to_change_ms"]["median"] == 1160
    assert signed["ack_to_change_ms"]["median"] == 1040
    assert signed["outside_polls_ms"]["median"] == (245 + 1740) / 2
    assert signed["recheck_fraction_of_field_time"]["median"] == pytest.approx((37 / 400 + 10 / 1920) / 2)
    assert signed["poll_fraction_of_ack_to_change"]["median"] == pytest.approx((35 / 280 + 60 / 1800) / 2)


@pytest.mark.parametrize("delay, duration", [(0, 0), (19, 20)])
def test_change_costs_omit_unmeasurable_poll_fraction_but_count_the_change(delay, duration):
    rows = signed_trace()[:4]
    rows[3].update(elapsed_ms=120 + delay, read_ms=duration, power=True)
    data = summarize([json.dumps(rows)])["first_change_costs_by_source"]
    assert data["live_initial"]["acknowledged"] == 0
    assert data["live_initial"]["poll_ms"] is None
    assert data["signed_baseline"]["no_power_change_observed"] == 0
    assert data["signed_baseline"]["poll_fraction_of_ack_to_change"] is None
    assert data["signed_baseline"]["outside_polls_ms"]["median"] == 0


def test_slow_old_reply_cannot_imply_a_late_poll_and_first_poll_change_is_not_a_stale_read():
    slow = signed_trace()
    slow[4].update(elapsed_ms=1420, read_ms=800)  # requested at +500, received at +1300
    immediate = signed_trace()
    immediate[3]["power"] = True
    data = summarize(map(json.dumps, [slow, immediate]))["first_change_costs_by_source"]["signed_baseline"]
    assert data["last_old_poll_start_ms"] == {"n": 1, "median": 500, "p90": 500}
    assert data["old_poll_started_at_or_after_ms"] == {"500": 1, "1000": 0, "2000": 0, "3000": 0}


def test_report_counts_recorded_paths_without_deducing_them_from_duration():
    rows = trace()
    rows[3]["readback_ms"] = {"ordered_ms": 15}
    rows[4].update(read_ms=631, readback_ms={"ordered_ms": 250, "topology_ms": 350, "node_ms": 31})
    rows[5]["readback_ms"] = {"topology_ms": 12, "node_ms": 8}
    rows[6]["read_ms"] = 631  # Historic records do not establish a fallback.
    data = summarize([json.dumps(rows)])["post_ack_by_path"]
    assert data["unclassified"] == 1
    assert data["ordered"]["ordered_ms"]["median"] == 15
    assert data["fallback"]["read_ms"]["n"] == 1
    assert data["fallback"]["ordered_ms"]["median"] == 250
    assert data["fallback"]["node_ms"]["median"] == 31
    assert data["fallback"]["topology_ms"]["median"] == 350
    assert data["separate"]["read_ms"]["median"] == 20


@pytest.mark.parametrize("bad", [
    False, {}, {"ordered_ms": True}, {"ordered_ms": -1}, {"node_ms": 9}, {"ordered_ms": 23},
    {"ordered_ms": 1, "private": "sensitive"}, {"node_ms": 11, "topology_ms": 16},
])
def test_invalid_path_data_does_not_disclose_values_or_drop_verified_turns(bad):
    rows = trace()
    rows[3]["readback_ms"] = bad
    data = summarize([json.dumps(rows)])
    assert data["post_ack_by_path"]["unclassified"] == 4
    assert data["acknowledged"] == 1 and "sensitive" not in json.dumps(data)


def test_report_separates_connections_from_reused_and_recovered_polls():
    rows = trace()
    rows[3]["readback_ms"] = {"connect_poll_ms": 15}
    rows[4]["readback_ms"] = {"reuse_ms": 7}
    rows[5]["readback_ms"] = {"reuse_ms": 5, "topology_ms": 6, "node_ms": 7}
    data = summarize([json.dumps(rows)])["post_ack_by_path"]
    assert data["unclassified"] == 1
    assert data["connect_poll"]["connect_poll_ms"]["median"] == 15
    assert data["reuse"]["reuse_ms"]["median"] == 7
    assert data["reuse_fallback"]["topology_ms"]["median"] == 6
    assert data["ordered"]["read_ms"] is None


def test_target_only_hint_cannot_be_counted_as_a_confirmed_change():
    rows = trace()
    rows[0] = dict(event="signed_baseline", elapsed_ms=30, verify_ms=2, power=False)
    rows[4]["readback_ms"] = {"unchanged_ms": 18}
    stats = summarize([json.dumps(rows)])
    assert stats["post_ack_by_path"]["unchanged"]["read_ms"]["median"] == 20
    rows[4]["power"] = True
    assert summarize([json.dumps(rows)])["excluded"] == 1


@pytest.mark.parametrize("value", [[False], [-2], {}, ["bad"], [10] * 9])
def test_invalid_probe_durations_are_not_observations(value):
    rows = trace()
    rows[0] = dict(event="signed_baseline", elapsed_ms=30, verify_ms=2, power=False)
    rows[2]["missed_probe_ms"] = value
    result = summarize([json.dumps(rows)])
    assert result["excluded"] == 1 and result["missed_probe_ms"] is None


def test_completed_queries_count_target_only_and_extra_node_before_a_positive_pair():
    rows = trace()
    rows[0] = dict(event="signed_baseline", elapsed_ms=30, verify_ms=2, power=False)
    rows[3]["readback_ms"] = {"connect_poll_ms": 17}
    rows[4]["readback_ms"] = {"unchanged_ms": 5}
    rows[5].update(probe_ms=0, readback_ms={"reuse_ms": 15})
    rows[6]["readback_ms"] = {"topology_ms": 5, "node_ms": 8}
    assert summarize([json.dumps(rows)])["post_ack_completed_queries"] == {
        "counted_polls": 4, "unclassified_or_fallback_polls": 0, "target_only_polls": 1,
        "pairs_after_probe": 1, "topology_requests": 3, "node_requests": 5,
        "logical_requests": 8, "two_requests_per_counted_poll": 8,
    }


def test_completed_queries_exclude_fallback_missing_and_impossible_timings():
    rows = trace()
    rows[3]["readback_ms"] = {"reuse_ms": 5, "topology_ms": 6, "node_ms": 7}
    rows[4].update(probe_ms=True, readback_ms={"reuse_ms": 10})
    rows[5].update(probe_ms=11, readback_ms={"reuse_ms": 18})
    data = summarize([json.dumps(rows)])["post_ack_completed_queries"]
    assert data["counted_polls"] == data["logical_requests"] == 0
    assert data["unclassified_or_fallback_polls"] == 4


def test_first_negative_hint_needs_the_verified_prewrite_observation():
    rows = trace()
    rows[0] = dict(event="signed_baseline", elapsed_ms=30, verify_ms=2, power=False)
    rows[3]["readback_ms"] = {"unchanged_ms": 11}
    assert summarize([json.dumps(rows)])["excluded"] == 1
    rows[3]["prewrite_reference"] = True
    assert summarize([json.dumps(rows)])["excluded"] == 1
    rows[1]["ordered_stream"] = True
    data = summarize([json.dumps(rows)])
    assert data["excluded"] == 0
    assert data["post_ack_completed_queries"]["target_only_polls"] == 1
    rows[3]["power"] = True
    assert summarize([json.dumps(rows)])["excluded"] == 1
    rows[3]["power"] = False
    rows[4]["prewrite_reference"] = True
    assert summarize([json.dumps(rows)])["excluded"] == 1



def test_full_signed_schedule_can_include_three_native_fallback_reads():
    rows = signed_trace()[:3]
    rows.extend(dict(event="read", elapsed_ms=500 + 250 * i, read_ms=20, power=False) for i in range(23))
    extra = dict(event="read", elapsed_ms=6500, read_ms=20, power=True)
    data = summarize(map(json.dumps, [rows, [*rows, extra], trace()[:3] + rows[3:]]))
    assert data["acknowledged"] == data["no_power_change_observed"] == 1
    assert data["excluded"] == 2


def test_gateway_parts_account_for_the_same_exchange_without_guessing_missing_spans():
    def sample(parts, extra=0):
        rows = trace()
        rows[2]["transport_ms"] = parts
        rows[2]["exchange_ms"] += extra
        for row in rows[2:]:
            row["elapsed_ms"] += extra
        return json.dumps(rows)

    good = dict(setup=1, connect=5, send=1, first_receive=8, finish=2)
    rows = [json.dumps(trace()), sample(good), sample(dict(good, connect=505), 500)]
    rows += [sample(x) for x in (None, {}, [], dict(good, setup=True), dict(good, send=-1, finish=4),
                                 dict(good, first_receive=9), dict(good, raw="private"))]
    result = summarize(rows)
    assert result["acknowledged"] == 10 and result["excluded"] == 0
    costs = result["gateway_transport"]
    assert (costs["measured"], costs["invalid"], costs["unmeasured"]) == (2, 7, 1)
    assert costs["phases_ms"]["connect"]["median"] == 255
    assert costs["phases_ms"]["first_receive"]["median"] == 8
    slow = costs["at_least_500_ms"]
    assert slow["exchanges"] == 1 and slow["phases_ms"]["connect"]["median"] == 505
    assert "private" not in json.dumps(result)


def test_up_to_three_late_samples_fit_only_the_signed_trace():
    rows = trace(change_at=None)
    rows[0] = dict(event="signed_baseline", power=False, elapsed_ms=30, verify_ms=2)
    for slot in (2625, 2875, 3125):
        rows.append(dict(event="read", elapsed_ms=rows[2]["elapsed_ms"] + slot + 10, read_ms=10, power=False,
                         late_slot_ms=slot, readback_ms={"unchanged_ms": 10}))
    while len(rows) < 29:
        rows.append(dict(event="read", elapsed_ms=rows[-1]["elapsed_ms"] + 125, read_ms=10, power=False))
    rows[-1]["power"] = True
    assert summarize([json.dumps(rows)])["acknowledged"] == 1
    assert summarize([json.dumps(rows + [rows[-1]])])["acknowledged"] == 0
    for invalid in (None, True, 2625.0, 2626, 2875):
        rows[5]["late_slot_ms"] = invalid
        assert summarize([json.dumps(rows)])["acknowledged"] == 0
    rows[5]["late_slot_ms"] = 2625
    rows[0] = trace()[0]
    assert summarize([json.dumps(rows)])["acknowledged"] == 0


@pytest.mark.parametrize("slots", [(1125, 1375), (1125, 1375, 1625, 2375)])
def test_extra_signed_midpoints_have_a_separate_bounded_trace_budget(slots):
    rows = trace(change_at=None)
    rows[0] = dict(event="signed_baseline", power=False, elapsed_ms=30, verify_ms=2)
    for slot in (*slots, 2625, 2875, 3125):
        rows.append(dict(event="read", elapsed_ms=rows[2]["elapsed_ms"] + slot + 10, read_ms=10, power=False,
                         late_slot_ms=slot, readback_ms={"unchanged_ms": 10}))
    while len(rows) < 29 + len(slots):
        rows.append(dict(event="read", elapsed_ms=rows[-1]["elapsed_ms"] + 125, read_ms=10, power=False))
    rows[-1]["power"] = True
    assert summarize([json.dumps(rows)])["acknowledged"] == 1
    for invalid in (True, 1125.0, 1250, 1375, 1126):
        rows[5]["late_slot_ms"] = invalid
        assert summarize([json.dumps(rows)])["acknowledged"] == 0
    del rows[5]["late_slot_ms"]
    assert summarize([json.dumps(rows)])["acknowledged"] == 0
