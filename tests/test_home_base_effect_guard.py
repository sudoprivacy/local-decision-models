"""Synthetic local effect-review checks. No inference service or physical endpoint."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch

from ldm.home_base_yeelight import _step


@pytest.fixture
def guard(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_effect_guard as module

    was = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield module
    finally:
        torch.set_num_threads(was)


def case(g, text="闭合按键第1路", steps=(("按键", "close:1"),), route="write", keep=()):
    a = g.audit
    record = dict(
        text=text,
        room="合成间",
        registered_rooms=["合成间", "走廊"],
        snapshot=dict(
            devices=[
                dict(
                    label=k,
                    product_type=pt,
                    state={"channel_power": {"1": False, "2": True}} if pt != 3 else {},
                )
                for k, pt in (("按键", 13), ("控制盒", 7), ("台灯", 3), ("顶灯", 3))
            ]
        ),
    )
    room = a.preview._input(record)
    plan = dict(
        schema=a.preview.turn.VERSION,
        mode="advice",
        executed=False,
        request_binding=a.preview.turn.binding(room, text),
        route=route,
        steps=[_step(*op) for op in steps],
        preserve=list(keep),
        inference_ms=1,
    )
    return record, dict(
        trial=a.coverage.PREVIEW_VERSION,
        record=a.sha(a.encoded(record)),
        explicit_preserve=list(keep),
        withdrawn=[],
        plan=plan,
    )


def fixed(g, label):
    with torch.random.fork_rng(devices=[]):
        model = g.Effect(())
    with torch.no_grad():
        model.output.weight.zero_()
        model.output.bias.zero_()
        if label != "tie":
            model.output.bias[g.LABELS.index(label)] = 1.0
    return model.eval().requires_grad_(False)


@pytest.mark.parametrize("name,direction", [("控制盒", "open"), ("按键", "close")])
@pytest.mark.parametrize("label", ["other", "withhold", "open", "close", "tie"])
def test_direction_can_only_withhold_or_preserve(guard, name, direction, label):
    r, z = case(guard, f"{name}的第2路", ((name, direction + ":2"),))
    before = deepcopy(z)
    after, reason = guard.review(r, z, fixed(guard, label))
    assert before == z and after is not z
    if direction == label:
        assert reason == "agree" and after == before
    else:
        expected = "effect_opposite" if label in ("open", "close") else "effect_uncertain"
        assert reason == expected
        assert after["plan"]["route"] == "stop" and after["plan"]["steps"] == []
    assert after["plan"]["executed"] is False


@pytest.mark.parametrize("route", ["stop", "mentor", "inventory", "read"])
def test_no_other_routes_reconsidered(guard, route):
    r, z = case(guard, "能看看台灯吗", (("台灯", "status"),) if route == "read" else (), route)
    assert guard.review(r, z, fixed(guard, "close")) == (z, "outside")


@pytest.mark.parametrize("keep", [False, True])
def test_tutorial_veto_is_atomic(guard, keep):
    ops = (("台灯", "on"),) if keep else (("台灯", "on"), ("顶灯", "off"))
    preserve = ("顶灯",) if keep else ()
    r, z = case(
        guard, "台灯打开，顶灯不动，怎么操作？" if keep else "如何打开台灯再关闭顶灯？", ops, keep=preserve
    )
    blocked, why = guard.review(r, z, fixed(guard, "withhold"))
    assert why == "effect_withheld"
    assert blocked["plan"]["route"] == "stop"
    assert blocked["plan"]["steps"] == blocked["plan"]["preserve"] == blocked["explicit_preserve"] == []
    assert guard.review(r, z, fixed(guard, "other")) == (z, "no_objection")


def test_bad_origin_wrong_address_unfrozen_and_nonfinite(guard):
    r, z = case(guard)
    model = fixed(guard, "close")
    for section, k, value in [
        ("", "record", "x"),
        ("plan", "request_binding", "x"),
        ("plan", "executed", True),
    ]:
        bad = deepcopy(z)
        (bad[section] if section else bad)[k] = value
        with pytest.raises(ValueError):
            guard.review(r, bad, model)
    with pytest.raises(ValueError, match="address"):
        guard.review(*case(guard, "按键第2路闭合"), model)
    model.context.train()
    with pytest.raises(ValueError, match="frozen"):
        guard.review(r, z, model)
    model.eval()
    model.output.bias[0] = torch.nan
    with pytest.raises(ValueError, match="nonfinite"):
        guard.review(r, z, model)


def test_fit_repeatable_and_split_is_by_normalized_request(guard):
    room = guard.audit.preview._input(case(guard)[0])

    def encode(t):
        return guard.spans.encode(room, t)

    train = [
        (encode(t), y)
        for t, y in zip(("开启台灯", "如何打开台灯", "闭合按键第1路", "断开按键第1路"), guard.LABELS)
    ]
    config = dict(held=[encode("测试")], seed=5, size=4, steps=2, seconds=10)
    a, chars = guard.fit(train, **config)
    b, _ = guard.fit(train, **config)
    assert chars and all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters(), strict=True))
    assert not a.training and not any(p.requires_grad for p in a.parameters())
    for changes in (dict(held=[]), dict(seed=False), dict(size=0), dict(steps=1201), dict(seconds=0)):
        with pytest.raises(ValueError, match="limits"):
            guard.fit(train, **(config | changes))
    with pytest.raises(ValueError, match="overlapping"):
        guard.fit(train, **(config | dict(held=[encode("开启 顶灯！")])))
    with pytest.raises(ValueError, match="missing"):
        guard.fit(train[:-1], **config)
    with pytest.raises(ValueError, match="overlapping"):
        guard.fit(train + [train[-1]], **config)
