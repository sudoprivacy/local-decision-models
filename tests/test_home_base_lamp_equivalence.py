from dataclasses import replace

import home_base_lamp_equivalence as eq
import pytest
import torch

from ldm.home_base import Device, Room

p = eq.plans
R = Room("后厅", (Device("球灯", "lamp"), Device("桌灯", "lamp")))
TEXT = "先开球灯后关桌灯，撤回第一项"
F = p.frames.identify(R, TEXT)
PARENT = "e" * 64
ROUTE = "c" * 64
REVIEW = "a" * 64
LINKS = ((0, 1, 2, 3),)
LABELS = (
    ("preserve", "off"),
    ("preserve", "off"),
    ("on", "preserve"),
    ("on", "preserve"),
    ("on", "off"),
    ("off", "on"),
)
EX = tuple(
    p.Example(p.frames.identify(R, f"球灯桌灯样本{i}"), "write", roles) for i, roles in enumerate(LABELS)
)
N = 9


@pytest.fixture(scope="module", autouse=True)
def one():
    n = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield
    finally:
        torch.set_num_threads(n)


def vectors():
    gen = torch.Generator().manual_seed(733)
    return tuple((e.frame.binding, torch.randn((4, N), generator=gen, dtype=torch.float64)) for e in EX)


def test_pair_transform_changes_only_intended_error_components():
    x = torch.arange(60, dtype=torch.float64).reshape(12, 5)
    z = x[:8].reshape(4, 2, 5)
    for arm in eq.ARMS:
        value = eq._paired(x, LINKS, arm)
        assert torch.equal(x[8:], value[8:])
        y = value[:8].reshape(4, 2, 5)
        torch.testing.assert_close(y.mean(0), z.mean(0))
        torch.testing.assert_close(y[0] - y[1], (1 if arm in ("plain", "context") else 2) * (z[0] - z[1]))
        scale = 2 if "contrast" in arm else 1
        torch.testing.assert_close(y[:2].mean(0) - y[2:].mean(0), scale * (z[:2].mean(0) - z[2:].mean(0)))


def test_context_always_uses_peer_within_request():
    inputs = vectors()
    x = eq._matrix(tuple(e.frame for e in EX), inputs, "context")
    for i, (_, q) in enumerate(inputs):
        torch.testing.assert_close(x[2 * i], torch.cat((q[1], q[2])))
        torch.testing.assert_close(x[2 * i + 1], torch.cat((q[2], q[1])))


@pytest.mark.parametrize("arm", eq.ARMS)
def test_scalar_batch_and_ridge_control(arm):
    key = eq.freeze(EX, (F,), LINKS, parent=PARENT, arm=arm)
    x = vectors()
    h = eq.train(EX, (F,), x, LINKS, parent=PARENT, arm=arm, contract=key)
    fs = tuple(e.frame for e in EX)
    pred = eq.predict(h, fs, x, arm=arm, contract=key)
    for f, v, e in zip(fs, x, pred, strict=True):
        assert eq.predict(h, (f,), (v,), arm=arm, contract=key) == (e,)
    if arm in ("plain", "context"):
        raw = eq._matrix(fs, x, arm)
        for name, model in h.items():
            target = [int(value == name) for e in EX for value in e.roles]
            ref = eq.ridge.fit(raw, target, contract=model.contract)
            torch.testing.assert_close(model.weight, ref.weight)
            assert model.intercept == pytest.approx(ref.intercept)
    with pytest.raises(ValueError):
        eq.predict(h, fs, x[::-1], arm=arm, contract=key)
    with pytest.raises(ValueError):
        eq.predict(h, fs, x, arm="plain" if arm != "plain" else "context", contract=key)
    with pytest.raises(ValueError):
        eq.train(EX, (F,), x, LINKS, parent=PARENT, arm=arm, contract=ROUTE)


@pytest.mark.parametrize(
    "bad",
    [
        (),
        ((0, 1, 2),),
        ((1, 1, 2, 3),),
        ((0, 1, 3, 5),),
        ((0, 1, 2, True),),
        ((2, 3, 0, 1),),
        ((0, 1, 2, 3), (0, 1, 2, 3)),
    ],
)
def test_reject_mispaired_training(bad):
    with pytest.raises(ValueError):
        eq.freeze(EX, (F,), bad, parent=PARENT, arm="contrast")


def test_no_reassignment_when_trigger_or_device_disagrees():
    prior = p.Prediction(F.binding, ROUTE, "one", ("on", "off"))
    rec = eq.Assignment(F.binding, PARENT, ("preserve", "off"))
    direct = p.Purpose(F.binding, REVIEW, "direct", "now")

    def evaluate(pred=prior, group=rec, task=direct):
        return eq.evaluate(R, TEXT, pred, group, task, route_key=ROUTE, member_key=PARENT, review_key=REVIEW)

    _, raw, final = evaluate()
    assert raw == final and final.steps == (("桌灯", "off"),) and final.preserve == ("球灯",)
    for route, decision in (("pair", "stop"), ("stop", "stop"), ("mentor", "mentor"), ("read", "stop")):
        assert evaluate(replace(prior, route=route))[2].route == decision
    assert evaluate(task=replace(direct, task="report"))[2].route == "stop"
    assert evaluate(group=replace(rec, roles=(None, "off")))[2].route == "stop"
    for wrong in (
        replace(rec, contract=ROUTE),
        replace(rec, binding=EX[0].frame.binding),
        replace(rec, roles=("status", "on")),
    ):
        with pytest.raises(ValueError):
            evaluate(group=wrong)
