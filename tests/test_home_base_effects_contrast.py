"""Tests use artificial tokens, never a field inventory or training corpus."""

from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ldm import home_base as h


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_effects_contrast as c

    with torch.random.fork_rng(devices=[]):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            yield c
        finally:
            torch.set_num_threads(threads)


def _row(c, i, *, names=("甲灯", "乙灯"), sep="，"):
    room = h.Room("试验间", tuple(h.Device(n, "lamp") for n in names))
    return c.effects.encode(room, f"{names[0]}{sep}{names[1]}测试{i}")


def _suite(c):
    anchors = [(_row(c, i), i % 9) for i in range(64)]
    variants = [(_row(c, i + 100), n) for i, n in enumerate(c.LABELS * 4)]
    return anchors, variants, [_row(c, 400)]


def _parent(c):
    vocab = tuple(sorted("测试零一二三四五六七八九"))
    return c.effects.EffectsHead(vocab).eval().requires_grad_(False)


def test_default_ends_cross_all_power_goals_and_two_inactive_variants(lab):
    assert lab.LABELS == (2, 6, 0, 8, 8, 2, 7, 1, 8, 8, 5, 6, 3, 8, 8, 5, 7, 4, 8, 8)
    lab._validate(*_suite(lab))


def test_block_shuffle_changes_only_order(lab):
    old, new, _ = _suite(lab)

    def batches(grouped):
        return list(lab._batches(old, new, seed=23, together=grouped, epochs=2))

    grouped, flat = batches(True), batches(False)
    assert grouped == batches(True) and flat == batches(False) and grouped != flat
    assert len(grouped) == len(flat) == 4
    for a, b in zip(grouped, flat, strict=True):
        assert a[:32] == b[:32]
        assert len(a) == len(b) == 72
        for i in (32, 52):
            assert a[i : i + 20] in [new[j : j + 20] for j in range(0, len(new), 20)]
    for experiment in (grouped, flat):
        for start in (0, 2):
            assert Counter(v for batch in experiment[start : start + 2] for v in batch[32:]) == Counter(new)


@pytest.mark.parametrize(
    "bad",
    ["role", "order", "boolean", "missing", "repeat", "old", "held", "size", "empty", "index", "duplicate"],
)
def test_bad_training_or_held_out_overlap_fails(lab, bad):
    old, new, held = _suite(lab)
    row, code = new[0]
    if bad == "role":
        new[0] = (replace(row, second=row.first), code)
    if bad == "order":
        new[0], new[1] = new[1], new[0]
    if bad == "boolean":
        new[2] = (new[2][0], False)
    if bad == "missing":
        new.pop()
    if bad == "repeat":
        new[20] = new[0]
    if bad == "old":
        old[1] = new[0]
    if bad == "held":
        held[0] = _row(lab, 100, names=("橱灯", "床边阅读灯"), sep=" 。 ")
    if bad == "size":
        old = old[:31]
    if bad == "empty":
        held.clear()
    if bad == "index":
        new[0] = (replace(row, first=True), code)
    if bad == "duplicate":
        held.append(old[5][0])
    with pytest.raises(ValueError, match="invalid_effects_contrast"):
        lab._validate(old, new, held)


@pytest.mark.parametrize("wrong", [dict(epochs=0), dict(seconds=301), dict(seed=True), dict(together=1)])
def test_invalid_fit_limit(lab, wrong):
    config = dict(seed=7, together=True, epochs=1, seconds=20)
    with pytest.raises(ValueError, match="invalid_effects_contrast"):
        lab.fit(_parent(lab), *_suite(lab), **(config | wrong))


def test_expiry_rejects_unfinished_fit(lab, monkeypatch):
    values = iter([0, 21])
    monkeypatch.setattr(lab, "time", SimpleNamespace(monotonic=lambda: next(values)))
    with pytest.raises(TimeoutError):
        lab.fit(_parent(lab), *_suite(lab), seed=7, together=True, epochs=1, seconds=20)


def test_training_does_not_mutate_source_and_is_reproducible(lab):
    before = _parent(lab)
    snapshot = {k: v.clone() for k, v in before.state_dict().items()}
    args = _suite(lab)

    def trial():
        return lab.fit(before, *args, seed=4, together=False, epochs=1, seconds=20)

    initial = torch.random.get_rng_state()
    a = trial()
    b = trial()
    assert torch.equal(initial, torch.random.get_rng_state())
    assert not any(m.training or any(p.requires_grad for p in m.parameters()) for m in (a, b, before))
    assert all(torch.equal(v, before.state_dict()[k]) for k, v in snapshot.items())
    assert any(not torch.equal(v, a.state_dict()[k]) for k, v in snapshot.items())
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
