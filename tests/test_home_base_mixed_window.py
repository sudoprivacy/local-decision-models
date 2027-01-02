"""Bounded CPU training, checkpoint isolation and position-specific disagreement."""

from pathlib import Path

import pytest
import torch
from safetensors.torch import load, save


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_mixed_window as win

    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(456)
            room = win.sp.h.Room(
                "房间", (win.sp.h.Device("甲", "lamp"), win.sp.h.Device("乙", "relay", (1, 2)))
            )

            def make(text, tag=0):
                return win.sp.encode(room, text), [(0, 1, tag)] if tag else []

            replay = [make("改甲"), make("泵和甲", 1), make("床旁甲", 2)]
            pairs = [(make("并列甲乙"), make("扇和甲乙", 1))]
            parent = win.sp.Tagger(tuple(sorted("开关有无灯风机"))).eval()
            yield win, parent, replay, pairs, dict(seeds=(9, 10), steps=1, seconds=10)
    finally:
        torch.set_num_threads(old)


def test_fit_restore_keeps_parent_and_batch_boundaries(lab):
    win, parent, replay, pairs, args = lab
    before = win._identity(parent)
    raw, pin = win.fit(parent, replay, pairs, **args)
    net = win.restore(parent, raw, pin)
    rows = [item[0] for item in replay] + [r for r, _ in pairs[0]]
    # One example cannot reach four training errors for any character.
    assert not any(any(bits) for bits in net.support)
    assert net.predict(rows) == parent.predict(rows) == [net.predict([r])[0] for r in rows]
    assert win._identity(parent) == before
    assert all(not n.training for n in net.nets)
    with pytest.raises(ValueError, match="checkpoint"):
        win.restore(parent, raw + b"x", pin)
    with pytest.raises(ValueError, match="parent_mismatch"):
        win.restore(win.sp.Tagger(tuple(parent.lookup)).eval(), raw, pin)
    with pytest.raises(ValueError, match="frozen_detector"):
        win.restore(parent.train(), raw, pin)


@pytest.mark.parametrize("fault", ["repeat", "reserved", "unused", "nonfinite", "shape"])
def test_invalid_frozen_state(lab, fault):
    win, parent, replay, pairs, args = lab
    state = load(win.fit(parent, replay, pairs, **args)[0])
    if fault == "repeat":
        for k in state:
            if k.startswith("0."):
                state["1." + k[2:]] = state[k].clone()
    elif fault == "reserved":
        state["support"][win.sp.UNKNOWN, 1] = True
    elif fault == "unused":
        state["label"] = torch.ones(2)
    elif fault == "nonfinite":
        state["0.emb.weight"][3, 0] = float("nan")
    else:
        state["0.emb.weight"] = torch.zeros(2, 3)
    raw = save(state)
    with pytest.raises(ValueError):
        win.restore(parent, raw, win.sha(raw))


def test_edit_requires_two_votes_and_training_support_at_the_same_position(lab):
    win, parent, *_ = lab
    word = win.sp.Row(("甲", "乙", "甲", "丙"), ((0, 1), (1, 2), (2, 3), (3, 4)))
    ids = [0, 1, 0, 2]
    hits = ((0, 2),)
    support = [[True, True], [True, False], [False, True]]

    def apply(a, b):
        return win._merge(word, hits, ids, a, b, support)

    assert apply([0.01, 0.001, 0.999, 0.001], [0.01, 0.8, 0.998, 0.001]) == ((1, 3),)
    assert apply([0.01, 0.99, 1, 0], [0.02, 0.99, 0.98, 0]) == hits
    assert win._merge(word, hits, ids, [0, 0, 1, 1], [0, 0, 1, 1], [[False, False]] * 3) == hits


def test_training_retains_size_and_contrast_requirements(lab):
    win, parent, replay, pairs, args = lab
    for reject in [dict(seeds=(4, 4)), dict(steps=0), dict(seconds=181)]:
        with pytest.raises(ValueError, match="limits"):
            win.fit(parent, replay, pairs, **(args | reject))
    with pytest.raises(ValueError, match="duplicate_span"):
        win.fit(parent, replay, 2 * pairs, **args)
    with pytest.raises(ValueError, match="invalid_span_contrast"):
        win.fit(parent, replay, [pairs[0][::-1]], **args)
