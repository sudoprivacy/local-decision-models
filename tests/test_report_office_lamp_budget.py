from copy import deepcopy

import pytest

from scripts.report_office_lamp_budget import summarize


def attempt(ack=840, fresh=50):
    return {
        "submitted": True, "correlated_id": True, "signed_baseline": True, "state_verified": True,
        "fresh_ms": fresh, "send": ack - 20, "ack": ack, "observed": ack + 1530,
        "trace": [[ack - 200, 0], [ack - 30, fresh], [ack, 0], [ack + 1010, 30], [ack + 1530, 30]],
        "dom": {"finalPaint": ack + 1810},
    }


def test_free_check_uses_paired_clocks_and_strict_threshold():
    rows = [attempt(840, 40), attempt(850, 80), attempt(700, 20)]
    before = deepcopy(rows)
    result = summarize(iter(rows))
    assert rows == before
    assert result["observed_under_target"] == 1
    assert result["already_at_or_over_target_before_check"] == 0
    assert result["enter_to_fresh_check_start_ms"]["median"] == 740
    assert result["missing_receipt_paint"] == 3
    zero = result["if_fresh_check_free"]
    assert zero["under_target"] == 2
    assert zero["enter_to_ack_ms"] == {"n": 3, "median": 770, "p90": 800}
    assert zero["still_missing_ms"] == {"n": 1, "median": 0, "p90": 0}
    assert result["post_ack_query_ms_per_turn"]["median"] == 60
    assert result["post_ack_other_ms_per_turn"]["median"] == 1470
    assert result["ack_to_first_new_read_ms"]["median"] == 1530
    assert result["enter_to_final_paint_ms"]["median"] == 2650
    assert result["old_query_started_at_least_1s_after_ack"] == 0


def test_first_read_is_new_and_one_paint_missing():
    a, b = attempt(), attempt()
    del a["trace"][3]
    del b["dom"]["finalPaint"]
    b["trace"][3][1] = 10
    result = summarize([a, b])
    assert result["last_old_query_start_after_ack_ms"] == {"n": 1, "median": 1000, "p90": 1000}
    assert result["old_query_started_at_least_1s_after_ack"] == 1
    assert result["missing_final_paint"] == 1
    assert result["enter_to_final_paint_ms"]["n"] == 1


@pytest.mark.parametrize("patch", [
    {"signed_baseline": 1}, {"correlated_id": False}, {"submitted": False}, {"state_verified": False},
    {"observed": None}, {"observed": 2000}, {"send": 842}, {"ack": True}, {"trace": []},
    {"trace": [[500, 0], [630, 50], [840, 0], [2370, 1610]]}, {"fresh_ms": 100},
])
def test_reject_unpaired_or_inconsistent_timelines(patch):
    result = summarize([{**attempt(), **patch}])
    assert result["included"] == 0 and result["excluded"] == 1
    assert result["enter_to_ack_ms"] is None


@pytest.mark.parametrize("target", [0, -1, 1.0, True])
def test_requires_positive_millisecond_target(target):
    with pytest.raises(ValueError):
        summarize([], target_ms=target)

def test_overruns_are_measured_at_query_start_even_if_no_final_paint():
    early, late = attempt(880), attempt(950)
    early["dom"]["receiptPaint"] = 83
    late.pop("dom")
    result = summarize([early, late])
    assert result["already_at_or_over_target_before_check"] == 2
    assert result["overrun_at_check_start_ms"] == {"n": 2, "median": 35, "p90": 70}
    assert result["enter_to_receipt_paint_ms"] == {"n": 1, "median": 83, "p90": 83}
    assert result["missing_receipt_paint"] == result["missing_final_paint"] == 1
