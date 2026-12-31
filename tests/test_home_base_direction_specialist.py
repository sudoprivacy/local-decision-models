"""Check the offline selector independently of any language or gateway."""

from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_direction_specialist as module

    return module


def confident(api, index):
    fx = api.effects
    return tuple(
        tuple(float(i == goal) for i in range(width))
        for goal, width in zip(fx.labels(index), (fx.power.COUNT, fx.EACH, fx.EACH), strict=True)
    )


def test_only_an_explicit_reversal_with_identical_protection_can_select_the_specialist(api):
    power = api.effects.power
    selected = set()
    for i, j in product(range(power.COUNT), repeat=2):
        if api.select(confident(api, i), confident(api, j)) is api.Arm.SPECIALIST:
            assert power.OTHER not in (i, j)
            selected.add((power.PAIRS[i], power.PAIRS[j]))
    assert selected == {
        (("on", "preserve"), ("off", "preserve")),
        (("off", "preserve"), ("on", "preserve")),
        (("preserve", "on"), ("preserve", "off")),
        (("preserve", "off"), ("preserve", "on")),
    }


def test_uncertainty_or_a_conflicting_auxiliary_answer_retains_the_original(api):
    pairs = api.effects.power.PAIRS
    old = confident(api, pairs.index(("on", "preserve")))
    new = confident(api, pairs.index(("off", "preserve")))
    for partial in ((new[0], old[1], new[2]), (new[0], (0.1, 0.9, 0.0, 0.0), new[2])):
        assert api.select(old, partial) is api.Arm.ORIGINAL
        assert api.select(partial, old) is api.Arm.ORIGINAL
    with pytest.raises(ValueError, match="scores"):
        api.select(old, (new[0], new[1], (float("nan"), 0.0, 1.0, 0.0)))
