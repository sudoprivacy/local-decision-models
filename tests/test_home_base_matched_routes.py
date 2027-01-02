from dataclasses import replace

import home_base_matched_routes as routes
import pytest
import torch

from ldm import home_base as home

p = routes.plans
ROOM = home.Room("南厅", (home.Device("柜灯", "lamp"), home.Device("窗灯", "lamp")))
HELD = (p.frames.identify(home.Room("北厅", (home.Device("边灯", "lamp"),)), "打开边灯吧"),)
PRIOR = tuple(
    p.Example(p.frames.identify(ROOM, text), "write", (role,))
    for text, role in [("柜灯亮", "on"), ("柜灯灭", "off")]
)
WORDS = ("立刻操作", "我同意照做", "只是引用", "取消", "帮我润色", "下个月再做")
BLOCKS = (
    routes.Block(ROOM, "关柜灯开窗灯", "write", ("off", "on"), WORDS),
    routes.Block(ROOM, "柜灯开窗灯不动", "write", ("on", "preserve"), WORDS),
    routes.Block(ROOM, "柜灯开着吗", "read", ("status",), WORDS),
)
SOURCE = "a" * 64
PARENT = "b" * 64
ROWS = PRIOR + tuple(e for b in BLOCKS for e in routes.examples(b))
FRAMES = tuple(e.frame for e in ROWS)
PROPOSALS = tuple(p.Prediction(e.frame.binding, SOURCE, "stop", e.roles) for e in ROWS)


def vectors():
    # Independent one-hot features for the three times and three scopes.
    result = []
    for e in ROWS:
        _, t, s = routes._targets(e)
        v = torch.zeros(6)
        v[routes.TIMING.index(t)] = 1
        v[3 + routes.SCOPE.index(s)] = 1
        result.append((e.frame.binding, v.repeat(len(e.roles) + 2, 1)))
    return tuple(result)


@pytest.fixture(scope="module", params=routes.ARMS)
def trained(request):
    n = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        args = dict(source=SOURCE, parent=PARENT, arm=request.param)
        key = routes.freeze(PRIOR, BLOCKS, HELD, **args)
        model = routes.train(PRIOR, BLOCKS, HELD, vectors(), **args, contract=key)
        yield model, dict(source=SOURCE, arm=request.param, contract=key)
    finally:
        torch.set_num_threads(n)


def test_matched_training_preserves_device_roles(trained):
    model, args = trained
    results = routes.predict(model, FRAMES, vectors(), PROPOSALS, **args)
    assert len(results) == len(ROWS)
    for x, e in zip(results, ROWS, strict=True):
        assert x.roles == e.roles and x.binding == e.frame.binding
        assert x.route == p._labels(e, "described")[0]
    unchanged = replace(PROPOSALS[2], roles=(None, "on"))
    (incomplete,) = routes.predict(model, FRAMES[2:3], vectors()[2:3], (unchanged,), **args)
    assert incomplete.roles == (None, "on")
    assert p.resolve(ROOM, BLOCKS[0].text, incomplete, contract=args["contract"]) == home.Decision("stop")


def test_head_and_slot_binding(trained):
    model, args = trained
    with pytest.raises(ValueError):
        routes.predict(model, FRAMES, vectors(), PROPOSALS[::-1], **args)
    with pytest.raises(ValueError):
        routes.predict(model, FRAMES, vectors()[::-1], PROPOSALS, **args)
    substitute = tuple(replace(item, contract=PARENT) for item in PROPOSALS)
    with pytest.raises(ValueError, match="head"):
        routes.predict(model, FRAMES, vectors(), substitute, **dict(args, source=PARENT))
    with pytest.raises(ValueError, match="head"):
        routes.predict(model, FRAMES, vectors(), PROPOSALS, **dict(args, contract=PARENT))
    first = dict(model[0])
    a, b = tuple(first)[:2]
    first[a], first[b] = first[b], first[a]
    with pytest.raises(ValueError, match="head"):
        routes.predict((first, *model[1:]), FRAMES, vectors(), PROPOSALS, **args)
    with pytest.raises(ValueError, match="training"):
        routes.train(PRIOR, BLOCKS[::-1], HELD, vectors(), parent=PARENT, **args)


@pytest.mark.parametrize(
    "words", [WORDS[:5], WORDS[:5] + ("",), WORDS[:5] + ("取消",), WORDS[:5] + ("开柜灯",)]
)
def test_no_unmatched_or_different_target(words):
    with pytest.raises(ValueError):
        routes.examples(replace(BLOCKS[0], qualifiers=words))


def test_no_overlapping_training_or_held_room():
    args = dict(source=SOURCE, parent=PARENT, arm="paired")
    for train, held in [(PRIOR + (ROWS[3],), HELD), (PRIOR, FRAMES[5:6])]:
        with pytest.raises(ValueError):
            routes.freeze(train, BLOCKS, held, **args)


def test_position_contrasts_preserve_means_and_unrelated_examples():
    a = torch.arange(3 * (2 + 2 * routes.SIZE), dtype=torch.float64).reshape(-1, 3)
    result = routes._contrast(a, 2)
    assert torch.equal(a[:2], result[:2])
    for before, after in zip(a[2:].chunk(2), result[2:].chunk(2), strict=True):
        assert torch.equal(before.mean(0), after.mean(0))
        assert torch.equal(after - after.mean(0), 2 * (before - before.mean(0)))


def test_exact_tie_cannot_propose_an_action(trained):
    model, args = trained
    bank = {k: replace(h, weight=torch.zeros_like(h.weight), intercept=0.0) for k, h in model[0].items()}
    result = routes.predict((bank, *model[1:]), FRAMES, vectors(), PROPOSALS, **args)
    assert all(p.route is None for p in result)


def test_flat_matches_separately_fitted_ridge_without_reweighting():
    n = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        args = dict(source=SOURCE, parent=PARENT, arm="flat")
        key = routes.freeze(PRIOR, BLOCKS, HELD, **args)
        model = routes.train(PRIOR, BLOCKS, HELD, vectors(), **args, contract=key)
        _check_flat(model)
    finally:
        torch.set_num_threads(n)


def _check_flat(model):
    features, _ = p._matrices(FRAMES, vectors())
    labels = [p._labels(row, "described")[0] for row in ROWS]
    for name, head in model[0].items():
        old = routes.ridge.fit(features, [int(y == name) for y in labels], contract=head.contract)
        assert torch.equal(head.center, old.center)
        torch.testing.assert_close(head.weight, old.weight, rtol=1e-12, atol=1e-12)
        assert head.intercept == pytest.approx(old.intercept, abs=1e-12)
