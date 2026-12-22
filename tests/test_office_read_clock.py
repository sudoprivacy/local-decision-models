import time

import pytest

from scripts import office_read_clock as clock

EPOCH = 1_800_000_000_000
START = clock.Mark(EPOCH, 55_000_000)
END = clock.Mark(EPOCH + 80, 135_231_000)


@pytest.mark.parametrize("value", [-5, 0, 41, 80, 85])
def test_exact_window_uses_monotonic_duration(value):
    assert clock.checked_read_ms(START, EPOCH + value, END) == 80.231


@pytest.mark.parametrize("value", [EPOCH - 6, EPOCH + 86, True, 1.5, None, 10**10])
def test_reject_wrong_timestamp(value):
    with pytest.raises(ValueError):
        clock.checked_read_ms(START, value, END)


@pytest.mark.parametrize("wall,elapsed", [(80, 86), (80, 74), (1, -1), (-1, 1)])
def test_reject_clock_disagreement(wall, elapsed):
    end = clock.Mark(EPOCH + wall, START.monotonic_ns + elapsed * 1_000_000)
    with pytest.raises(ValueError, match="Inconsistent"):
        clock.checked_read_ms(START, EPOCH, end)


def test_reject_interrupted_mark(monkeypatch):
    ticks = iter((11, 5_000_012))
    monkeypatch.setattr(clock.time, "perf_counter_ns", lambda: next(ticks))
    with pytest.raises(ValueError, match="Uncertain"):
        clock.mark()


def test_mark_uses_unix_epoch_and_rounded_milliseconds(monkeypatch):
    assert abs(clock.mark().unix_ms - time.time_ns() / 1_000_000) < 1000
    monkeypatch.setattr(clock, "_wall_ns", lambda: EPOCH * 1_000_000 + 500_000)
    assert clock.mark().unix_ms == EPOCH + 1
