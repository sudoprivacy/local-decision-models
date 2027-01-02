from dataclasses import replace
from itertools import product

import home_base_speaker as s
import pytest
import torch

from ldm.home_base import Decision, Device, Room

p = s.plans
R = Room("东厢", (Device("边灯", "lamp"), Device("顶灯", "lamp")))
TEXT = "顶灯开启，边灯保持不动"
F = p.frames.identify(R, TEXT)
KEY = "a" * 64
DR = "b" * 64
RV = "c" * 64
TAGS = ("direct", "adopt", "report", "report", "cancel", "later", "format", "direct")
EX = tuple(
    p.Example(
        p.frames.identify(R, ("顶灯边灯" if i % 2 else "顶灯") + f"案例{i}"),
        "write" if tag in s.ACTIVE else "mentor" if tag == "later" else "stop",
        ("on", "preserve") if i % 2 else ("on",),
    )
    for i, tag in enumerate(TAGS)
)
LABELS = tuple((x.frame.binding, k) for x, k in zip(EX, TAGS, strict=True))


@pytest.fixture(scope="module", autouse=True)
def one():
    n = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield
    finally:
        torch.set_num_threads(n)


def inputs():
    rng = torch.Generator().manual_seed(14)
    return tuple(
        (e.frame.binding, torch.randn(len(e.roles) + 2, 10, generator=rng, dtype=torch.float64)) for e in EX
    )


@pytest.mark.parametrize("arm", s.ARMS)
def test_speaker_contrast_matches_weighted_normal_equations(arm):
    x = inputs()
    fs = tuple(e.frame for e in EX)
    k = s.freeze(EX, LABELS, (F,), parent=KEY, arm=arm)
    head = s.train(EX, LABELS, (F,), x, parent=KEY, arm=arm, contract=k)
    ids = list(range(8)) if arm == "general" else [0, 1, 2, 3, 7]
    assert ids == s._selection(LABELS, arm)
    target = torch.tensor([1.0 if TAGS[i] in ("direct", "adopt") else -1.0 for i in ids], dtype=torch.float64)
    weights = torch.tensor([len(ids) / (2 * int((target == y).sum())) for y in target], dtype=torch.float64)
    values = s._features(fs, x, arm)[ids]
    center = values.T @ weights / len(ids)
    torch.testing.assert_close(head.center, center)
    X = torch.nn.functional.normalize(values - center)
    X = torch.cat((X, torch.ones((len(ids), 1), dtype=X.dtype)), dim=1)
    penalty = torch.eye(X.shape[1], dtype=X.dtype)
    penalty[-1, -1] = 0
    coeff = torch.linalg.solve((X.T * weights) @ X + penalty, (X.T * weights) @ target)
    torch.testing.assert_close(head.weight, coeff[:-1])
    assert head.intercept == pytest.approx(coeff[-1].item())
    out = s.predict(head, fs, x, contract=k, arm=arm)
    for f, v, result in zip(fs, x, out, strict=True):
        (one,) = s.predict(head, (f,), (v,), contract=k, arm=arm)
        assert one.binding == result.binding == f.binding
        assert one.margin == pytest.approx(result.margin)
    with pytest.raises(ValueError):
        s.predict(head, fs, x[::-1], contract=k, arm=arm)
    with pytest.raises(ValueError):
        s.predict(head, fs, x, contract=DR, arm=arm)


def test_device_mean_and_split_consistency():
    x = inputs()
    fs = tuple(e.frame for e in EX)
    for k, (_, a) in enumerate(x):
        torch.testing.assert_close(s._features(fs, x, "members")[k], a[1:-1].mean(0))
    for bad in (LABELS[:-1], LABELS[::-1], ((EX[0].frame.binding, "report"), *LABELS[1:])):
        with pytest.raises(ValueError):
            s.freeze(EX, bad, (F,), parent=KEY, arm="whole")
    with pytest.raises(ValueError):
        s.freeze(EX, LABELS, (fs[0],), parent=KEY, arm="whole")


def decide(vote, route="one", purpose="direct"):
    roles = ("status", "status") if route == "read" else ("on", "preserve")
    proposal = p.Prediction(F.binding, DR, route, roles)
    task = p.Purpose(F.binding, RV, purpose, "now")
    return s.reviewed(R, TEXT, proposal, task, vote, plan_key=DR, purpose_key=RV, speaker_key=KEY)


@pytest.mark.parametrize("route,x", tuple(product(("stop", "mentor", "one", "read"), (-1.0, 0.0, 1.0))))
def test_veto_is_whole_plan_only(route, x):
    vote = s.Vote(F.binding, KEY, x)
    result = decide(vote, route)
    if route == "one":
        assert result == (Decision("write", (("顶灯", "on"),), ("边灯",)) if x > 0 else Decision("stop"))
    else:
        assert result.route == route
    assert decide(vote, "one", "report").route == "stop"


def test_reject_wrong_votes_even_after_stop():
    valid = s.Vote(F.binding, KEY, 1.0)
    for changed in (
        replace(valid, contract=DR),
        replace(valid, binding=DR),
        replace(valid, margin=float("nan")),
        replace(valid, margin=True),
    ):
        with pytest.raises(ValueError):
            decide(changed, "stop")
