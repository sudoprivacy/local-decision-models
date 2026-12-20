import json

import pytest

from scripts.report_office_entry_activity import _counters, _pause, summarize


def evidence():
    points = [[t, 1, 0, t * 10000, t * 2000000, int(t >= 110), 0, 0, 0, 0, 0] for t in range(0, 211, 10)]
    row = dict(inventory=False, sent=True, entry_ms=300, text="omit input", activity=points,
               dom=dict(painted=440, finalPaint=1100, failed=False, visible="visible", visibleEnd="visible", cleared=True),
               metrics=dict(before_room_read=30, room_read_to_decision_ms=750, room_read=70,
                            scene_catalog_inference_ms=100, room_model_inference_ms=690, scene_catalog=120,
                            room_model=600, collection_count_3s=3, collection_longest_ms=180,
                            collection_end_before_entry_ms=150, collection_generation=2),
               checkpoints=[["user", 20], ["context", 50]])
    data = dict(records=[row], hardware_writes=0, phase="done", closed=True,
                traffic=dict(http=1, ws=1, off_host=0))
    history = dict(unchanged=True, hardware_writes=0, seq=500, records=[
        [500, [["user", -280], ["context", -250]],
         [["input", -100], ["SkillsMiddleware.before_agent", -95], ["MemoryMiddleware.before_agent", -77],
          ["HarnessMemoryMiddleware.before_model", -66], ["model", -31]]]])
    return data, history


def test_only_time_inside_the_input_interval_is_attributed():
    data, history = evidence()
    result = summarize([data], history)
    assert result["monitored_turns"] == 1
    item = result["longest_input_interval"]
    assert (item["input_ms"], item["gc_overlap_ms"], item["gc_duration_ms"]) == (150, 100, 180)
    assert item["covered_ms"] == 139
    assert (item["flat_ms"], item["flat_cpu_ms"]) == (79, 80)
    assert "omit input" not in json.dumps(result)


def test_unknown_is_distinct_from_zero_and_one_sample_has_no_process_time():
    assert _pause({}, 300, 50, 200) == {}
    assert _pause(dict(collection_count_3s=0), 300, 50, 200) == {"gc_overlap_ms": 0}
    points = evidence()[0]["records"][0]["activity"]
    assert "cpu_ms" not in _counters(points, 101, 115)


def test_all_checkpoint_windows_preserve_missing_coverage_and_bound_pause():
    data, history = evidence()
    stages = summarize([data], history)["stages"]
    assert sum(v["median_ms"] for v in stages.values()) == 300
    assert sum(v["longest"]["gc_overlap_ms"] for v in stages.values()) == 150
    final = stages["model_to_plugin"]["longest"]
    assert final["duration_ms"] == 31
    assert "cpu_ms" not in final and "flat_ms" not in final
    assert stages["last_context_to_input"]["longest"]["flat_ms"] == 79


def test_model_to_plugin_only_uses_points_inside_the_final_span():
    data, history = evidence()
    row = data["records"][0]
    row["metrics"].update(collection_end_before_entry_ms=4, collection_longest_ms=33)
    row["activity"].extend(
        [t, 1, 0, t * 10000, t * 2000000, 1, 0, 0, 0, 0, 0] for t in range(220, 321, 10)
    )
    stages = summarize([data], history)["stages"]
    final = stages["model_to_plugin"]["longest"]
    assert (final["covered_ms"], final["flat_ms"], final["flat_cpu_ms"]) == (19, 19, 20)
    assert final["gc_overlap_ms"] == 27
    assert stages["before_model_to_model"]["longest"]["gc_overlap_ms"] == 6
    assert stages["last_context_to_input"]["longest"]["gc_overlap_ms"] == 0


def test_checkpoint_report_does_not_accept_missing_mandatory_input_coverage():
    data, history = evidence()
    data["records"][0]["activity"] = data["records"][0]["activity"][:-2]
    with pytest.raises(ValueError, match="uncovered interval"):
        summarize([data], history)


def with_memory():
    data, history = evidence()
    row = data["records"][0]
    row["activity"].insert(0, [-10, 1] + [0] * 9)
    row["activity"].append([310, 2, 0, 3100000, 620000000, 1, 0, 0, 0, 0, 0])
    row["memory"] = [[-10, 300, 2000, 5000, 700, 95], [0, 310, 2000, 5000, 710, 95],
                     [310, 740, 1900, 5100, 820, 93]]
    return data, history


def test_memory_counters_allow_a_trimmed_working_set_and_report_bracketing_error():
    data, history = with_memory()
    group = summarize([data], history)["entry_memory"]["first_in_browser"]
    assert group == dict(count=1, max_bracket_extra_ms=22, medians=dict(
        entry_ms=300, bracket_extra_ms=22, page_faults=440, initial_working_set_kib=2000,
        working_set_delta_kib=-100, private_delta_kib=100, available_mib=700, memory_load_percent=95))
    data, history = evidence()
    assert "entry_memory" not in summarize([data], history)


def test_continuous_and_separated_queries_keep_their_own_counters():
    from scripts.report_office_entry_activity import _memory_groups

    data, _ = with_memory()
    data["records"].extend([dict(data["records"][0], prior_idle_ms=t) for t in (1500, 120000, 3000)])
    groups = _memory_groups([data])
    assert {k: r["count"] for k, r in groups.items()} == dict(first_in_browser=1, follow_up=2, after_120s=1)


@pytest.mark.parametrize("i,j,value", [(0, 0, -5), (1, 1, 299), (1, 0, -10), (2, 5, 101),
                                         (2, 1, True), (1, 4, -1), (2, 0, 200)])
def test_bad_memory_trace_cannot_support_a_breakdown(i, j, value):
    data, history = with_memory()
    data["records"][0]["memory"][i][j] = value
    with pytest.raises(ValueError, match="memory"):
        summarize([data], history)


@pytest.mark.parametrize("change", [dict(collection_end_before_entry_ms=3010), dict(collection_count_3s=0),
                                    dict(collection_generation=3), dict(collection_longest_ms=True)])
def test_bad_observation_is_rejected(change):
    data, history = evidence()
    data["records"][0]["metrics"].update(change)
    with pytest.raises(ValueError):
        summarize([data], history)


@pytest.mark.parametrize("index,value", [(0, 20), (1, -1), (2, 51), (4, 0), (7, "count")])
def test_counter_reset_or_bad_time_is_rejected(index, value):
    data, history = evidence()
    data["records"][0]["activity"][8][index] = value
    with pytest.raises(ValueError):
        summarize([data], history)


def test_repeated_pause_does_not_count_twice_or_imply_an_idle_host():
    from scripts.report_office_entry_activity import _deferred

    def turn(count, age):
        return dict(entry_ms=300, metrics=dict(idle_collections=count, idle_collection_ms=500,
                                              idle_end_before_entry_ms=age))

    result = _deferred([turn(2, 900), turn(2, 6000), turn(4, 140)])
    assert result["observed_turns"] == 3
    assert result["distinct_completions"] == 2
    assert result["skipped_between_samples"] == 1
    assert result["ended_before_enter"] == 1
    assert result["ended_at_or_after_enter"] == 1
    assert result["min_end_to_enter_ms"] == -160
    with pytest.raises(ValueError):
        _deferred([turn(3, 1000), turn(2, 1000)])
    with pytest.raises(ValueError):
        _deferred([turn(0, 900)])
