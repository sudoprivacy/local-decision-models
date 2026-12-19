import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from office_clock_bounds import Timing, measure, observed_after

E = 1_800_000_000_000


def burst(t, shift=-400):
    # Strongly asymmetric, with a 40 ms intersection for the offset.
    return [(t, t + shift + 10, t + 300), (t + 500, t + shift + 700, t + 730)]


A, B = burst(E - 5000), burst(E + 5000)


def test_asymmetric_links_and_delayed_site_clock():
    result = measure(A, B, E, E + 1250 - 400, max_span_ms=12000)
    assert result == Timing(1236, 1284)
    assert result.earliest_ms < 1250 < result.latest_ms
    assert observed_after(iter(A), iter(B), E, E - 500, E + 850, max_span_ms=12000, deadline_ms=1284) == result


def test_clock_ahead_and_unequal_delays():
    result = measure(burst(E - 9000, 911), burst(E + 5000, 911),
                     E, E + 911 + 400.5, max_span_ms=20000)
    assert result == Timing(386, 435)


@pytest.mark.parametrize("bad", [[], A[:1], A[::-1], [A[0], A[0]], [(E, E, E - 1), A[1]],
                                 [A[0], (E, E - 900, E + 5)], [A[0], (E, float("nan"), E + 10)]])
def test_bad_probes(bad):
    with pytest.raises(ValueError):
        measure(bad, B, E, E + 850, max_span_ms=12000)


@pytest.mark.parametrize("value", [1, True, 0, "time", None, float("inf"), float("nan"), E * 1000])
def test_units(value):
    with pytest.raises(ValueError):
        measure(A, B, E, value, max_span_ms=12000)


def test_offset_step_overlap_expiry_and_window():
    with pytest.raises(ValueError, match="offset changed"):
        measure(A, burst(E + 5000, -200), E, E + 850, max_span_ms=12000)
    with pytest.raises(ValueError, match="bracketed"):
        measure(A, B, E - 6000, E + 850, max_span_ms=12000)
    with pytest.raises(ValueError, match="too far"):
        measure(A, B, E, E + 850, max_span_ms=10000)
    with pytest.raises(ValueError, match="outside"):
        measure(A, B, E, E + 4700, max_span_ms=12000)


@pytest.mark.parametrize("prior, final, limit", [(-410, 850, 1500), (-800, -395, 1500),
                                                (-500, 850, 1283), (-800, -700, 1500)])
def test_never_treat_uncertainty_as_a_pass(prior, final, limit):
    with pytest.raises(ValueError, match="order and deadline"):
        observed_after(A, B, E, E + prior, E + final, max_span_ms=12000, deadline_ms=limit)
