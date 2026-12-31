"""Only synthetic markers and controls for the offline scope continuation."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch

from ldm import home_base as h


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_scope_contrast as c

    prior = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.set_num_threads(1)
        try:
            yield c
        finally:
            torch.set_num_threads(prior)


def sample(c):
    room = h.Room("试验间", tuple(h.Device(n, "lamp") for n in ("甲灯", "乙灯")))

    def row(i):
        return c.numbers.encode(room, f"甲灯，乙灯 测试{i}")

    head = c.roles.RoleHead(tuple(sorted("测试零一二三四五六七八九"))).eval().requires_grad_(False)
    return (
        head,
        [(row(i), i % 4) for i in range(40)],
        [(row(i + 100), label) for i, label in enumerate(c.LABELS * 8)],
        [row(900)],
    )


def fit(c, args, **kw):
    return c.fit(*args, **(dict(seed=71, epochs=2, seconds=15) | kw))


def test_two_epochs_are_repeatable_and_do_not_change_parent(lab):
    case = sample(lab)
    parent = case[0]
    prior = deepcopy(parent.state_dict())
    first = fit(lab, case)
    second = fit(lab, case)
    assert not first.training and first.lookup == parent.lookup
    assert all(not p.requires_grad for p in first.parameters())
    assert all(torch.equal(p, prior[k]) for k, p in parent.state_dict().items())
    assert all(torch.equal(p, second.state_dict()[k]) for k, p in first.state_dict().items())
    assert any(not torch.equal(p, prior[k]) for k, p in first.state_dict().items())


@pytest.mark.parametrize(
    "fault",
    [
        "order",
        "bool",
        "label",
        "initial",
        "held",
        "anchors",
        "duplicate",
        "incomplete",
        "revision",
        "inf",
        "parent",
    ],
)
def test_malformed_data_and_contamination(lab, fault):
    case = sample(lab)
    parent, old, new, held = case
    if fault == "order":
        new[0], new[4] = new[4], new[0]
    if fault == "bool":
        new[4] = (new[4][0], True)
    if fault == "label":
        old[0] = (old[0][0], 4)
    if fault == "initial":
        held.append(old[0][0])
    if fault == "held":
        other = h.Room("乙室", tuple(h.Device(n, "lamp") for n in ("丙灯", "丁灯")))
        held.append(lab.numbers.encode(other, "丙灯。丁灯测试100"))
    if fault == "anchors":
        old[0] = new[0]
    if fault == "duplicate":
        new[1] = new[0]
    if fault == "incomplete":
        new.pop()
    if fault == "revision":
        parent.revision_only = True
    if fault == "inf":
        parent.choice[-1].bias.fill_(torch.inf)
    if fault == "parent":
        parent.train()
    with pytest.raises(ValueError, match="invalid_scope_contrast"):
        fit(lab, case)


@pytest.mark.parametrize("options", [dict(seed=True), dict(epochs=0), dict(epochs=9), dict(seconds=301)])
def test_bad_training_limits(lab, options):
    with pytest.raises(ValueError, match="invalid_scope_contrast"):
        fit(lab, sample(lab), **options)


def test_timeout_does_not_return_partial_weights(lab, monkeypatch):
    from types import SimpleNamespace

    times = iter((0, 21))
    monkeypatch.setattr(lab, "time", SimpleNamespace(monotonic=lambda: next(times)))
    with pytest.raises(TimeoutError):
        fit(lab, sample(lab))
