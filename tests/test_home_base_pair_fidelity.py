"""Aggregate-only diagnostics distinguish action errors from reference gaps."""

from pathlib import Path

import pytest

from ldm.home_base import Decision, Device, Room

ROOM = Room("试验屋", (Device("窗边灯1", "lamp"), Device("窗边灯10", "lamp"), Device("吊灯", "lamp")))
TEXT = "开窗边灯10，关窗边灯1，只做第一件"
A, B = "窗边灯10", "窗边灯1"
KEEP = Decision("write", ((A, "on"),), (B,))
OLD = Decision("write", KEEP.steps)


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_pair_fidelity as f

    return f


def test_incomplete_archive_is_never_silently_upgraded(module):
    s = module.measure(ROOM, TEXT, OLD, KEEP)
    assert s["reference_gap"] == s["extra_protection_only"] == s["same_actions"] == 1
    assert s["strict"] == s["action_mismatch"] == 0
    assert not OLD.preserve
    s = module.measure(ROOM, TEXT, KEEP, OLD)
    assert s["missing_protection"] == s["preservation_only"] == 1
    assert s["strict"] == s["reference_gap"] == s["extra_protection_only"] == 0
    s = module.measure(ROOM, TEXT, OLD, OLD)
    assert s["reference_gap"] == s["strict"] == 1


def test_direction_error_on_one_named_lamp_with_incomplete_reference(module):
    d = Decision("write", ((A, "off"),), (B,))
    s = module.measure(ROOM, TEXT, OLD, d)
    assert s["reference_gap"] == s["operation_mismatch"] == s["power_reversed"] == 1
    assert s["target_mismatch"] == s["preservation_only"] == s["strict"] == 0


def test_partial_or_extra_operation_is_counted_once_per_turn(module):
    d = Decision("write", ((A, "off"), (B, "off")))
    s = module.measure(ROOM, TEXT, KEEP, d)
    assert s["action_mismatch"] == s["changed_protected"] == s["additional_target"] == 1
    assert s["power_reversed"] == s["missing_protection"] == 1
    s = module.measure(ROOM, TEXT, d, KEEP)
    assert s["missing_target"] == 1 and s["additional_target"] == 0
    assert module.measure(ROOM, TEXT, d, Decision("write", d.steps[::-1]))["strict"] == 1


def test_wrong_parameter_not_confused_with_wrong_power(module):
    s = module.measure(
        ROOM,
        "窗边灯1不动，窗边灯10调到37%",
        Decision("write", ((A, "brightness:37"),), (B,)),
        Decision("write", ((A, "brightness:73"),), (B,)),
    )
    assert s["operation_mismatch"] == 1
    assert s["power_reversed"] == s["target_mismatch"] == 0


def test_stops_and_bad_routes_are_separate_from_wrong_action(module):
    s = module.measure(ROOM, TEXT, Decision("mentor"), KEEP)
    assert s["unexpected_write"] == 1
    assert module.measure(ROOM, TEXT, KEEP, Decision("stop"))["withheld"] == 1
    s = module.measure(ROOM, TEXT, Decision("mentor"), Decision("stop"))
    assert s["strict"] == s["writes"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        Decision("write"),
        Decision("stop", KEEP.steps),
        Decision("write", KEEP.steps * 2),
        Decision("write", KEEP.steps, (A,)),
        Decision("write", ((A, "preserve"),)),
        Decision("write", KEEP.steps, (B, B)),
        Decision("unknown"),
    ],
)
def test_reject_malformed_decisions(module, bad):
    with pytest.raises(ValueError):
        module.measure(ROOM, TEXT, KEEP, bad)


def test_invalid_reference_and_duplicate_records(module):
    for bad in [
        Decision("write", (("吊灯", "on"),)),
        Decision("write", ((A, "brightness:55"),)),
        Decision("write", ((A, "status"),)),
    ]:
        with pytest.raises(ValueError):
            module.measure(ROOM, TEXT, bad, KEEP)
    with pytest.raises(ValueError):
        module.measure(ROOM, "关窗边灯10", KEEP, KEEP)
    example = (ROOM, TEXT, KEEP, KEEP)
    with pytest.raises(ValueError):
        module.audit([example, example])
    with pytest.raises(ValueError):
        module.audit([])
    summary = module.audit([example])
    assert summary["strict"] == 1 and all(type(v) is int for v in summary.values())
    assert A not in str(summary)
