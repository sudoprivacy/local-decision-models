import home_base_lamp_turn as task
import home_base_lamp_turn_plan as plans
import pytest
import torch

from ldm import home_base as h

NAMES = ("甲灯", "乙灯", "丙灯", "丁灯")
ROOM = h.Room("书房", tuple(h.Device(n, "lamp") for n in NAMES) + (h.Device("窗帘", "curtain"),))


@pytest.fixture
def sample(monkeypatch):
    monkeypatch.setattr(task.torch, "get_num_threads", lambda: 1)
    y = torch.arange(4).repeat(4)
    x = torch.nn.functional.one_hot(y, 4).double()[:, None, :].repeat(1, 4, 1)
    old = x[:8]
    known = (y[:8] == 0).long()
    groups = dict(families=("p",) * 8 + ("q",) * 8, older_groups=tuple("abcdefgh"), test_groups=("held",))
    return (x, y, old, known), groups


def test_order_and_batch_invariance(sample):
    args, groups = sample
    x, y, _, _ = args
    model = task.fit(*args, **groups)
    before = x.clone()
    a, b, mask = model.predict(x.flip(1))
    assert torch.equal(a, y)
    assert torch.equal(b, (y == 0).long())
    assert torch.equal(mask, y == 0)
    assert model.predict(x[:1])[2].item()
    assert torch.equal(x, before)


@pytest.mark.parametrize(
    "which", ["partial", "overlap", "earlier", "missing", "dtype", "dims", "extra", "repeat", "width"]
)
def test_incomplete_arms_and_leakage(sample, which):
    args, groups = sample
    x, y, old, previous = args
    if which == "partial":
        y[0] = 1
    if which == "overlap":
        groups["test_groups"] = ("p",)
    if which == "earlier":
        groups["test_groups"] = ("b",)
    if which == "missing":
        groups["families"] = ()
    if which == "dtype":
        previous = previous.bool()
    if which == "dims":
        y = y[:, None]
    if which == "extra":
        previous[0] = 4
    if which == "repeat":
        groups["families"] = ("a",) * 8 + ("z",) * 8
    if which == "width":
        old = old[:, :, :2]
    with pytest.raises(ValueError):
        task.fit(x, y, old, previous, **groups)


def test_no_silent_tie_or_invalid_score(sample):
    args, groups = sample
    model = task.fit(*args, **groups)
    x = args[0]
    center, weight, bias = model.purpose
    tied = task.Turn((center, torch.zeros_like(weight), torch.zeros_like(bias)), model.immediate)
    kind, _, mask = tied.predict(x)
    assert kind.eq(-1).all() and not mask.any()
    with pytest.raises(ValueError):
        model.predict(x[:, :, :2])
    with pytest.raises(ValueError):
        task.Turn((center, weight * float("nan"), bias), model.immediate).predict(x)


def plan(text, roles, **overrides):
    opts = dict(
        now=True,
        expected_binding=plans.binding(ROOM, text, NAMES),
        elapsed_ms=12.3,
        registered_rooms=("书房", "卧室"),
    )
    return plans.advise(ROOM, text, NAMES, roles, **(opts | overrides))


@pytest.mark.parametrize("text", ["乙灯不用动，甲灯调到53%", "甲灯调到53%，乙灯不用动"])
def test_advice_preserves_target_and_brightness(text):
    result = plan(text, (2, 1, 0, 0))
    assert result["steps"] == [dict(device="甲灯", operation="brightness", value=53)]
    assert result["preserve"] == ["乙灯"]
    assert result["mode"] == "advice" and result["executed"] is False
    assert result["route"] == "write" and result["inference_ms"] == 12.3


@pytest.mark.parametrize(
    "text,roles",
    [
        ("乙灯关，甲灯调到53%", (4, 2, 0, 0)),
        ("乙灯保持，甲灯调到53%", (3, 1, 0, 0)),
        ("把甲灯和乙灯都打开，再开窗帘", (3, 3, 0, 0)),
        ("甲灯开，乙灯不变，丙灯关闭", (3, 1, 0, 4)),
        ("甲灯开，乙灯不变", (3, 0, 0, 0)),
        ("甲灯开，乙灯不变", (3, 5, 0, 0)),
        ("甲灯开，乙灯不变", (3, 0, 1, 0)),
        ("甲灯和乙灯都不动", (1, 1, 0, 0)),
        ("甲灯调到50%，乙灯调到10%", (2, 2, 0, 0)),
        ("甲灯调到50%或10%，乙灯别动", (2, 1, 0, 0)),
        ("甲灯调到120%，乙灯别动", (2, 1, 0, 0)),
        ("卧室的甲灯打开，乙灯关闭", (3, 4, 0, 0)),
    ],
)
def test_drop_the_whole_plan(text, roles):
    r = plan(text, roles)
    assert r["route"] == "stop" and not r["steps"] and not r["preserve"] and r["executed"] is False


def test_later_is_not_a_booking_or_a_write():
    assert plan("以后再开甲灯，关闭乙灯", (3, 4, 0, 0), now=False)["route"] == "stop"
    res = plan("开甲灯，关闭乙灯", (3, 4, 0, 0))
    assert res["steps"] == [dict(device="甲灯", operation="on"), dict(device="乙灯", operation="off")]


@pytest.mark.parametrize(
    "kwargs", [{"now": 1}, {"elapsed_ms": float("nan")}, {"elapsed_ms": -2}, {"expected_binding": "wrong"}]
)
def test_reject_bad_receipts(kwargs):
    with pytest.raises(ValueError):
        plan("开甲灯，关乙灯", (3, 4, 0, 0), **kwargs)


def test_wrong_catalog_and_role_types():
    with pytest.raises(ValueError):
        plans.binding(ROOM, "开甲灯，关乙灯", (*NAMES[:3], "落地灯"))
    for roles in [(3, False, 0, 0), (3, 4, 0), (3, 4, 0, -1)]:
        with pytest.raises(ValueError):
            plan("开甲灯，关乙灯", roles)


def test_reordered_questions_need_their_own_binding_and_keep_target_names():
    text = "开甲灯，关乙灯"
    reverse = NAMES[::-1]
    pin = plans.binding(ROOM, text, reverse)
    assert pin != plans.binding(ROOM, text, NAMES)
    with pytest.raises(ValueError, match="mismatched_lamp_turn"):
        plan(text, (3, 4, 0, 0), expected_binding=pin)
    result = plans.advise(ROOM, text, reverse, (0, 0, 4, 3), now=True, expected_binding=pin, elapsed_ms=2)
    assert result["steps"] == plan(text, (3, 4, 0, 0))["steps"]
