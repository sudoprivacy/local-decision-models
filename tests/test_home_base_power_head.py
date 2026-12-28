"""The offline two-lamp head has no dispatch capability."""

from pathlib import Path

import pytest
import torch

from ldm import home_base as h


@pytest.fixture
def head(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_power_head

    initial = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield home_base_power_head
    finally:
        torch.set_num_threads(initial)


ROOM = h.Room(
    "练习室",
    (
        h.Device("灯1", "lamp"),
        h.Device("灯10", "lamp"),
        h.Device("墙面键", "panel", (1,)),
        h.Device("窗灯", "lamp"),
    ),
)
TEXT = "先说灯10，再说灯1"


def test_complete_assignments_rebind_in_mention_order(head):
    assert len(head.PAIRS) == len(set(head.PAIRS)) == 8
    assert ("preserve", "preserve") not in head.PAIRS
    for i, pair in enumerate(head.PAIRS):
        expected = dict(zip(("灯10", "灯1"), pair, strict=True))
        plan = head.proposal(ROOM, TEXT, i)
        assert dict(plan.steps) == {n: v for n, v in expected.items() if v != "preserve"}
        assert plan.preserve == tuple(n for n, v in expected.items() if v == "preserve")
        assert head.label(ROOM, TEXT, plan) == i
    assert head.proposal(ROOM, TEXT, head.OTHER) == h.Decision("stop")
    assert head.proposal(ROOM, "先灯1后灯10", head.PAIRS.index(("off", "on"))).steps == (
        ("灯1", "off"),
        ("灯10", "on"),
    )


@pytest.mark.parametrize("text", ["灯10", "灯10，灯10", "灯1和墙面键", "灯1灯10窗灯", "其它"])
def test_exact_target_domain(head, text):
    with pytest.raises(ValueError, match="two_named_lamps_required"):
        head.proposal(ROOM, text, 0)
    with pytest.raises(ValueError, match="two_named_lamps_required"):
        head.label(ROOM, text, h.Decision("stop"))


@pytest.mark.parametrize(
    "plan",
    [
        h.Decision("read"),
        h.Decision("stop"),
        h.Decision("write", (("灯1", "on"),)),
        h.Decision("write", (("灯1", "brightness/30"),), ("灯10",)),
        h.Decision("write", (("灯10", "off"), ("灯1", "on"), ("窗灯", "off"))),
        h.Decision("write", (("灯10", "on"),), ("窗灯",)),
    ],
)
def test_other_never_implies_an_executable_pair(head, plan):
    assert head.label(ROOM, TEXT, plan) == head.OTHER


@pytest.mark.parametrize(
    "plan",
    [
        None,
        h.Decision("write"),
        h.Decision("write", (("灯1", "on"), ("灯1", "off"))),
        h.Decision("write", (("灯1", "on"),), ("灯1",)),
        h.Decision("write", (("灯1", "on"),), ("灯10", "灯10")),
        h.Decision("write", (("灯1", "preserve"), ("灯10", "on"))),
    ],
)
def test_malformed_target(head, plan):
    with pytest.raises(ValueError):
        head.label(ROOM, TEXT, plan)


def test_invalid_or_ambiguous_scores(head):
    for code in (True, -1, head.COUNT, 1.0):
        with pytest.raises(ValueError, match="invalid_power_option"):
            head.proposal(ROOM, TEXT, code)
    for scores in ([], [0] * 8, [0] * 10, [float("nan")] * 9, [float("inf")] * 9, [True] * 9):
        with pytest.raises(ValueError, match="invalid_plan_scores"):
            head.choose(scores)
    assert head.choose([1.0, 1.0] + [0.0] * 7) == head.OTHER
    assert head.choose([0.5] + [0.0] * 8) == 0
    assert head.choose([0.5] + [0.0] * 8, require_majority=True) == head.OTHER
    assert head.choose([0.0, 0.501] + [0.0] * 7, require_majority=True) == 1


def test_fit_reload_and_invalid_inputs(head):
    x = torch.eye(head.COUNT)
    labels = list(range(head.COUNT))
    model = head.fit(x, labels)
    assert torch.equal(model.center, x.double().mean(dim=0))
    copy = head.PowerHead(model.center.clone(), model.weight.clone(), model.offset.clone())
    v = copy.scores(x)
    assert [head.choose(s) for s in v] == labels
    assert all(abs(sum(row) - 1) < 1e-10 for row in v)
    reverse = copy.scores(x.flip(0))
    assert [head.choose(s) for s in reverse] == labels[::-1]
    for row, expected in zip(reverse, v[::-1], strict=True):
        assert row == pytest.approx(expected, rel=0, abs=1e-14)
    assert model.scores(x) == v
    for bad in (labels[:-1], [True] + labels[1:], [1] + labels[1:], labels[:-1] + [10]):
        with pytest.raises(ValueError):
            head.fit(x, bad)
    for bad in (x[:, :-1], x * float("nan"), model.center[None, :]):
        with pytest.raises(ValueError):
            copy.scores(bad)
    with pytest.raises(ValueError, match="invalid_power_head"):
        head.PowerHead(model.center, model.weight[:, 1:], model.offset)
    with pytest.raises(ValueError, match="invalid_power_head"):
        head.PowerHead(model.center, model.weight, model.offset * float("inf"))
