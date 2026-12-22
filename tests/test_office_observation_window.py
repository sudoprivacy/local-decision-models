from threading import current_thread, main_thread

import pytest

from scripts.office_observation_window import _compare, measure_window


def test_cost_from_start_not_completion_and_separate_sensor_drift():
    result = _compare((1, 1.20, ("stable", "light")), ("stable", "dark"), 1.25, 1.33, 1.4)
    assert result == dict(age_ms=250, ready_ms=50, same_devices=True, same_sensors=False,
                          live_ms=70, queue_ms=80)
    assert "age_ms" not in _compare(None, ("stable", "light"), 1.2, 1.2, 1.3)
    assert not _compare((1, 1.2, ("off", 0)), ("on", 0), 1.25, 1.25, 1.31)["same_devices"]


@pytest.mark.parametrize("sent,ready", [(1.2, 1.4), (1.25, 1.1)])
def test_no_retroactive_hits(sent, ready):
    with pytest.raises(ValueError):
        _compare((sent, ready, ("private", 1)), ("private", 1), 1.25, 1.3, 1.4)


@pytest.mark.parametrize("period,phases", [(499, [1]), (2001, [100]), (500, [-1]), (500, [500]),
                                           (500, [False]), (500, [5] * 33), (500, [])])
def test_window_outside_bounds_never_reads(period, phases):
    with pytest.raises(ValueError):
        measure_window(pytest.fail, pytest.fail, phases, period_ms=period)


def test_renewal_does_not_leak_data_and_does_not_replace_reference():
    calls = []

    def observe():
        reference = current_thread() is main_thread()
        calls.append(reference)
        return ("secret", "new" if reference else "old")

    data = measure_window(observe, lambda: True, [180])
    assert calls.count(True) == 1
    assert calls.count(False) == len(data["refresh_ms"]) == 2
    assert "secret" not in repr(data)
    assert data["records"][0]["same_devices"] and not data["records"][0]["same_sensors"]


@pytest.mark.parametrize("value", [None, ("ok",), ("ok", None)])
def test_incomplete_read_stops_window(value):
    with pytest.raises(RuntimeError, match="Invalid or revoked"):
        measure_window(lambda: value, lambda: True, [350])


def test_expired_before_and_during_sample():
    with pytest.raises(RuntimeError, match="window closed"):
        measure_window(pytest.fail, lambda: False, [40])
    active = iter([True, False])
    with pytest.raises(RuntimeError, match="Invalid or revoked"):
        measure_window(lambda: (1, 2), lambda: next(active), [20])


def test_failed_refresh_does_not_start_foreground_request():
    reads = []

    def failing():
        reads.append(1)
        raise PermissionError("read expired")

    with pytest.raises(PermissionError, match="read expired"):
        measure_window(failing, lambda: True, [0, 250])
    assert reads == [1]
