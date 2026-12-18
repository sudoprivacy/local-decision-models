import pytest
from home_departure_spoken import check_routes, spoken_checks


def item(kind="now", **changes):
    return {**dict(case=kind, raw_preserved=True, reads=1, count=13, named=True, targets=15,
                   direct=True, stop="offer", first="run_scene"), **changes}


def test_same_command_appears_in_every_control():
    cases = list(spoken_checks("离开"))
    assert len(cases) == len(set(t for _, t in cases)) == 30
    for i in range(0, 30, 5):
        assert all(cases[i][1] in x[1] for x in cases[i:i+5])
    results = [item(k) for k, _ in cases]
    assert check_routes(cases, results)["cancel", "direct"] == 6
    assert check_routes(cases, results)["quote", "direct"] == 6


@pytest.mark.parametrize("change", [
    {"targets": 14}, {"direct": 1}, {"named": False}, {"reads": 2}, {"raw_preserved": False}, {"count": 12},
])
def test_incomplete_receipts_cannot_pass(change):
    with pytest.raises(ValueError):
        check_routes([("now", "测试")], [item(**change)])


def test_missing_and_misaligned_rows_are_rejected():
    for cases, logs in (([], []), ([], [item()]), ([("later", "测试")], [item()])):
        with pytest.raises(ValueError):
            check_routes(cases, logs)


def test_false_success_and_unexpected_booking_remain_visible():
    cases = list(spoken_checks("离开"))[:5]
    seen = [item(direct=False), item("cancel", stop="booking"), item("later", stop="no_command", first="hold"),
            item("except", stop="plan_error"), item("quote", stop="advice_only")]
    assert check_routes(cases, seen) == {
        ("now", "prompt"): 1, ("cancel", "booking"): 1, ("later", "no_immediate_plan"): 1,
        ("except", "check"): 1, ("quote", "check"): 1,
    }
