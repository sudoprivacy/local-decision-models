from dataclasses import replace

import home_base_lamp_coverage as check
import pytest
import torch
from home_base_lamp_package import Planner
from home_base_lamp_turn import Turn
from home_base_lamp_turn_plan import binding

from ldm import home_base as h

NAMES = ("甲灯", "乙灯", "丙灯", "丁灯")
ROOM = h.Room("办公室", tuple(h.Device(n, "lamp") for n in NAMES))
TEXT = "打开甲灯，乙灯别动"
PIN = binding(ROOM, TEXT, NAMES)


def weights(classes, idx):
    hold = torch.zeros(classes, dtype=torch.float64)
    if idx >= 0:
        hold[idx] = 1
    return torch.zeros(6, dtype=torch.float64), torch.zeros(6, classes, dtype=torch.float64), hold


def fixture():
    targets = torch.tensor(
        [[3, 1, 0, 0], [3, 4, 0, 0], [0, 5, 5, 0], [0, 2, 0, 1], [0, 0, 4, 1], [3, 0, 3, 0]]
    )
    x = torch.nn.functional.one_hot(targets, 6).double()
    center = torch.zeros(6, dtype=torch.float64)
    named = torch.zeros((12, 2), dtype=torch.float64)
    named[0, 0] = 1
    named[1:6, 1] = 1
    roles = torch.zeros((12, 5), dtype=torch.float64)
    roles[1:6] = torch.eye(5)
    model = Planner(
        NAMES, center, (named, center[:2]), (roles, center[:5]), Turn(weights(6, 0), weights(2, 1))
    )
    return model, (x[:4], targets[:4], tuple("abcd")), (x[4:], targets[4:], tuple("ef"))


def test_freezes_all_existing_heads_except_roles(monkeypatch):
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    model, a, b = fixture()
    old = model.role[0].clone()
    result = check.fit(model, a, b, test_groups=("reserved",))
    assert result.planner.center is model.center and result.planner.membership is model.membership
    assert result.planner.turn is model.turn and result.planner.role is not model.role
    assert torch.equal(model.role[0], old)
    for row, n in zip(a[0], (1, 2, 0, 1), strict=True):
        raw, guarded, pred = result.compare(ROOM, TEXT, row, elapsed=0, pin=PIN)
        assert pred == n
        assert not raw["executed"] and not guarded["executed"]


@pytest.mark.parametrize("idx", [-1, 0, 1, 2])
def test_disagreement_or_tie_stops_every_step_and_never_adds_one(idx):
    model, a, _ = fixture()
    result = check.Candidate(model, weights(3, idx))
    for row, n in zip(a[0][:2], (1, 2), strict=True):
        raw, guarded, pred = result.compare(ROOM, TEXT, row, elapsed=0, pin=PIN)
        assert pred == idx
        assert raw["route"] == "write" and len(raw["steps"]) == n
        if n == idx:
            assert guarded == raw
        else:
            assert guarded["route"] == "stop" and not guarded["steps"] and not guarded["preserve"]
        assert guarded["executed"] is False
    stopped = replace(result, planner=replace(model, turn=Turn(weights(6, 0), weights(2, 0))))
    raw, guarded, _ = stopped.compare(ROOM, TEXT, a[0][0], elapsed=1, pin=PIN)
    assert raw == guarded and raw["route"] == "stop"
    with pytest.raises(ValueError, match="mismatched"):
        result.compare(ROOM, TEXT, a[0][0], elapsed=1, pin="f" * 64)


@pytest.mark.parametrize(
    "fault",
    [
        "overlap",
        "reserved",
        "one",
        "too_many",
        "two_levels",
        "mix",
        "two_kept",
        "neg",
        "high",
        "dtype",
        "threads",
        "incomplete",
        "bad_width",
        "invalid_input",
    ],
)
def test_refuse_broken_groups_or_targets(monkeypatch, fault):
    monkeypatch.setattr(torch, "get_num_threads", lambda: 2 if fault == "threads" else 1)
    model, a, b = fixture()
    x, y, k = b
    if fault == "overlap":
        k = ("d", "f")
    if fault == "reserved":
        k = ("reserved", "f")
    if fault == "bad_width":
        x = x[:, :, :-1]
    if fault == "dtype":
        y = y.float()
    if fault == "invalid_input":
        x[0, 0, 0] = float("nan")
    if fault == "incomplete":
        a[1][3, 1] = 3
    bad = dict(
        one=[0, 1, 0, 0],
        too_many=[1, 3, 4, 0],
        two_levels=[2, 2, 0, 0],
        mix=[3, 5, 0, 0],
        two_kept=[1, 1, 0, 0],
        neg=[-1, 1, 0, 0],
        high=[6, 1, 0, 0],
    )
    if fault in bad:
        y[0] = torch.tensor(bad[fault])
    with pytest.raises(ValueError):
        check.fit(model, a, (x, y, k), test_groups=("reserved",))


def test_penalty_matches_squared_output_difference_and_leaves_other_rows_alone():
    _, a, _ = fixture()
    x, y, _ = a
    y[1] = y[0]
    batch = (x, y, ("pair", "pair", "other", "other"))
    gen = torch.Generator().manual_seed(12)
    design = torch.randn((8, 7), generator=gen, dtype=torch.float64)
    original = design.clone()
    changed = check._penalize_order(design, batch, ((0, 1),))
    assert torch.equal(design, original) and torch.equal(changed[4:], design[4:])
    w = torch.randn((7, 5), generator=gen, dtype=torch.float64)
    z = torch.nn.functional.one_hot(y[y != 0] - 1, 5)
    raw = design @ w + 0.25
    new = changed @ w + 0.25
    expected = (raw - z).square().sum() + 4 * (raw[:2] - raw[2:4]).square().sum()
    torch.testing.assert_close((new - z).square().sum(), expected)


@pytest.mark.parametrize(
    "pairs", [(), [(0, 1)], ((False, 1),), ((0, 2),), ((1, 1),), ((1, 0), (0, 1)), ((1, -1),), ((0,),)]
)
def test_bad_order_pairs(pairs):
    _, _, b = fixture()
    with pytest.raises(ValueError):
        check._penalize_order(torch.ones(4, 12), b, pairs)


def test_pairs_only_on_same_family_and_identical_lamp_targets(monkeypatch):
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    model, a, b = fixture()
    x, y, _ = b
    with pytest.raises(ValueError, match="unmatched"):
        check.fit(model, a, (x, y, ("e", "e")), test_groups=("held",), order_pairs=((0, 1),))
    y[1] = y[0]
    with pytest.raises(ValueError, match="unmatched"):
        check.fit(model, a, b, test_groups=("held",), order_pairs=((0, 1),))
    group = (x, y, ("e", "e"))
    result = check.fit(model, a, group, test_groups=("held",), order_pairs=((0, 1),))
    other = check.fit(model, a, group, test_groups=("held",))
    assert not torch.equal(result.planner.role[0], other.planner.role[0])
    assert all(torch.equal(first, second) for first, second in zip(result.count, other.count, strict=True))
