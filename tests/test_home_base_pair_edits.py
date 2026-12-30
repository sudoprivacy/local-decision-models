"""Offline two-lamp edit diagnostics. No keys, services, or real room records."""

import base64
import hashlib
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from ldm import home_base as home

PIN = "b" * 64


@pytest.fixture
def edits(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_pair_edits

    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield home_base_pair_edits
    finally:
        torch.set_num_threads(old)


def samples(mod):
    # Independent synthetic channels for route and each position's requested state.
    rows = [("now", *p) for p in mod.PLANS] + [(v, None, None) for v in ("stop", "mentor", "other")]
    x = torch.zeros(len(rows), 3, 12)
    for i, (scope, first, second) in enumerate(rows):
        x[i, 0, mod.pair.ROUTES.index(scope)] = 1
        pos = 0 if "withdraw" not in (first, second) else 1 + (first, second).index("withdraw")
        for j, act in enumerate((first, second), 1):
            x[i, j, mod.GOALS.index(act) if act else 4] = 1
            x[i, j, 5 + pos] = 1
    return x.repeat(6, 1, 1), rows * 6


def catalog():
    return home.Room("合成客厅", tuple(home.Device(n, "lamp") for n in ("灯带2", "灯带1", "壁灯")))


def rec(mod, x, text):
    qs = mod.pair.questions(catalog(), text, shifted=False)
    raw = x.bfloat16().contiguous().view(torch.uint8).numpy().tobytes()
    scores = [
        dict(ms=94, tokens=75, input=mod.pair.letter.binding(q), p=[0.6, 0.1, 0.1, 0.1], peak=0.6) for q in qs
    ]
    return dict(
        size=x.shape[1],
        readout=base64.b64encode(raw).decode(),
        digest=hashlib.sha256(raw).hexdigest(),
        scores=scores,
    )


def test_roundtrip_and_exclusion_of_controls(edits):
    x, y = samples(edits)
    model = edits.fit(x, y, contract=PIN)
    outputs = model.predict(x, contract=PIN)
    assert [a.agreed() for a in outputs] == [r[1:] if r[0] == "now" else r[0] for r in y]
    buf = edits.pack(model)
    restored = edits.restore(buf, digest=hashlib.sha256(buf).hexdigest(), contract=PIN)
    assert restored.predict(x, contract=PIN) == outputs
    x[[i for i, r in enumerate(y) if r[0] != "now"], 1:] *= 12
    other = edits.fit(x, y, contract=PIN)
    for name in ("scope", "joint", "remaining", "position"):
        assert torch.equal(getattr(model, name).weight, getattr(other, name).weight)
    with pytest.raises(ValueError, match="contract"):
        restored.predict(x, contract="a" * 64)
    with pytest.raises(ValueError, match="archive"):
        edits.restore(buf + b"!", digest=hashlib.sha256(buf).hexdigest(), contract=PIN)
    with pytest.raises(ValueError, match="contract"):
        edits.restore(buf, digest=hashlib.sha256(buf).hexdigest(), contract="c" * 64)
    with pytest.raises(ValueError, match="heads"):
        replace(model, position=model.scope)
    with pytest.raises(ValueError, match="width"):
        restored.predict(x[:, :, :2], contract=PIN)


@pytest.mark.parametrize(
    "label",
    [
        ("now", "withdraw", "withdraw"),
        ("now", "preserve", "withdraw"),
        ("stop", "on", "withdraw"),
        ("now", "off", None),
        ("now", "x", "on"),
        ("mentor", "preserve", None),
        ("one", "off", "on"),
        ("now",),
    ],
)
def test_invalid_training(edits, label):
    x, y = samples(edits)
    y[0] = label
    with pytest.raises(ValueError, match="label"):
        edits.fit(x, y, contract=PIN)


@pytest.mark.parametrize(
    "one,two",
    [
        (None, ("on", "off")),
        (("off", "on"), ("on", "off")),
        (("preserve", "on"), ("withdraw", "on")),
        (("on", "withdraw"), ("on", "preserve")),
    ],
)
def test_reject_incomplete_or_inconsistent(edits, one, two):
    assert edits.Alternatives("now", one, two).agreed() is None
    assert edits.Alternatives("stop", one, two).agreed() == "stop"
    with pytest.raises(ValueError):
        edits.Alternatives("now", ("preserve", "preserve"), one)


def test_edit_position_cannot_create_the_surviving_goal(edits):
    v = edits._decode("now", ("withdraw", "on"), "first", ("on", None))
    assert v.split is None and v.agreed() is None
    v = edits._decode("now", ("withdraw", "on"), None, ("off", "on"))
    assert v.split is None and v.agreed() is None
    v = edits._decode("now", ("withdraw", "on"), "first", (None, "on"))
    assert v.agreed() == ("withdraw", "on")


@pytest.mark.parametrize(
    "goal,text",
    [
        (("withdraw", "off"), "灯带1开、灯带2关，前一项撤销，后面的照做。"),
        (("on", "withdraw"), "灯带1开、灯带2关，第二项取消，只做第一项。"),
        (("on", "preserve"), "灯带1要打开，灯带2照旧。"),
        (("preserve", "off"), "灯带1不用动，灯带2要关。"),
    ],
)
def test_bound_yeelight_preview(edits, goal, text):
    x, y = samples(edits)
    model = edits.fit(x, y, contract=PIN)
    record = rec(edits, x[y.index(("now", *goal))], text)
    saved = deepcopy(record)
    out = edits.preview(catalog(), text, record, model, contract=PIN)
    assert record == saved
    names = ("灯带1", "灯带2")
    assert out["withdrawn"] == [n for n, k in zip(names, goal, strict=True) if k == "withdraw"]
    assert out["explicit_preserve"] == [n for n, k in zip(names, goal, strict=True) if k == "preserve"]
    p = out["plan"]
    assert p["executed"] is False and p["mode"] == "advice" and p["inference_ms"] == 94
    assert p["preserve"] == out["explicit_preserve"] + out["withdrawn"]
    assert [(s["device"], s["operation"]) for s in p["steps"]] == [
        (n, k) for n, k in zip(names, goal, strict=True) if k in ("on", "off")
    ]
    with pytest.raises(ValueError, match="receipt"):
        edits.preview(catalog(), text + "？", record, model, contract=PIN)
    away = "配餐间的" + text
    r = rec(edits, x[y.index(("now", *goal))], away)
    result = edits.preview(catalog(), away, r, model, contract=PIN, registered_rooms=("合成客厅", "配餐间"))
    assert result["plan"]["route"] == "stop" and not result["plan"]["steps"]
    assert not result["withdrawn"] and not result["explicit_preserve"]


@pytest.mark.parametrize("selected", [None, "stop", "other", "mentor"])
def test_outside_never_writes(edits, selected):
    v = edits._preview(catalog(), "灯带1和灯带2开了吗", selected, 30, ())
    assert v["plan"]["route"] == ("mentor" if selected == "mentor" else "stop")
    assert v["plan"]["steps"] == [] and v["plan"]["executed"] is False
    assert v["explicit_preserve"] == v["withdrawn"] == []
