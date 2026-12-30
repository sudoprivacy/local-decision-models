"""Synthetic tests for layout sensitivity independent of the trained checkpoint."""

from copy import deepcopy
from pathlib import Path

import pytest

from ldm.home_base import Device, Room


@pytest.fixture
def suite(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_contact_stability as stability

    room = Room("书房", (Device("橡木按键", "panel", (1, 2)),))
    extra = Room("工作间", (Device("钢制模块", "relay", (1,)),))
    args = room, "闭合橡木按键第1路", extra, "关于钢制模块第一路，能不能请你先告诉我如何接通"
    batches = stability.layouts(*args)
    assert len(batches) == 15 and len({name for name, _, _ in batches}) == len(batches)
    target = batches[0][1][1]
    assert all(target == batch[slot] for _, batch, slot in batches)
    assert {len(batch) for _, batch, _ in batches} == {1, 2, 3, 4}
    assert {slot for _, _, slot in batches} == {0, 1, 2}
    assert batches[1][1] == stability.alias.questions(room, args[1])

    def simulate(change=None):
        results = []
        for i, (name, rows, slot) in enumerate(batches):
            values = [[1.0] + [0.0] * (len(row["codes"]) - 1) for row in rows]
            if change:
                change(name, slot, values)
            tr = stability.score_batch(rows, lambda _, v=values, t=i: (v, t), turn_review=len(rows) == 4)
            results.append(dict(name=name, trace=tr))
        return results

    return stability, args, simulate


def test_measured_baseline_is_not_a_decision(suite):
    mod, args, simulate = suite
    scores = simulate()
    original = deepcopy(scores)
    result = mod.measure(*args, scores)
    assert result.identical_repeat and not result.duplicate_disagreement
    assert result.changed_choice == result.changed_distribution == ()
    assert result.worst_delta == 0 and result.experiment == mod.sha(mod.encoded(scores))
    assert scores == original and not hasattr(result, "steps") and not hasattr(result, "plan")
    layouts = mod.layouts(*args)
    layouts[3][1][1]["state"].clear()
    assert layouts[3][1][2]["state"] and layouts[0][1][1]["state"]


def test_separate_argmax_vector_repeat_and_duplicate(suite):
    mod, args, simulate = suite

    def change(name, slot, values):
        if name in ("again4", "long3"):
            values[slot][:2] = [0.25, 0.75]
        if name == "first3":
            values[slot][:2] = [0.9, 0.1]
        if name == "twins":
            values[1][:2] = [0.5, 0.5]

    result = mod.measure(*args, simulate(change))
    assert not result.identical_repeat and result.duplicate_disagreement
    assert result.changed_choice == ("long3", "again4")
    assert result.changed_distribution == ("first3", "long3", "again4")
    assert result.worst_delta == 0.75


@pytest.mark.parametrize("fault", ["missing", "reorder", "hash", "pick", "shape", "nan", "neighbor", "id"])
def test_reject_unbound_layouts(suite, fault):
    mod, args, simulate = suite
    scores = simulate()
    entry = scores[1]
    if fault == "missing":
        scores.pop()
    if fault == "reorder":
        scores.reverse()
    if fault == "hash":
        entry["trace"]["h"] = "x" * 64
    if fault == "pick":
        entry["trace"]["votes"][2][0] = None
    if fault == "shape":
        entry["trace"]["votes"][2][1] = "not_probabilities"
    if fault == "nan":
        entry["trace"]["votes"][0][1][1] = float("nan")
    if fault == "neighbor":
        args = *args[:-1], args[-1] + "呢"
    if fault == "id":
        entry["name"] = "three"
    with pytest.raises(ValueError):
        mod.measure(*args, scores)
