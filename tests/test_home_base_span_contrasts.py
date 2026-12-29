"""Synthetic checks for local adaptation without device execution."""

from pathlib import Path

import pytest
import torch

from ldm import home_base as h


@pytest.fixture
def trial(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_span_contrasts as trainer

    s = trainer.spans
    room = h.Room("工作间", (h.Device("面板", "panel", (1, 2)), h.Device("闸盒", "relay", (1, 2))))

    def sample(text, mark="", tag=s.EXTRA):
        marks = []
        if mark:
            pos = text.index(mark)
            marks.append((pos, pos + len(mark), tag))
        return s.encode(room, text), marks

    old = [
        sample("接通面板第一路"),
        sample("请开启通风机", "通风机"),
        sample("落地灯旁的面板合上", "落地灯", s.CONTEXT),
    ]
    t = "面板的第1路断开，然后接通闸盒第2路"
    pairs = [(sample(t), sample(t + "，还有路灯也开一下", "路灯"))]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(352)
        parent = s.Tagger(s.vocabulary([r for r, _ in old])).eval()
    prev = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield trainer, parent, old, pairs, dict(seed=42, steps=2, size=8, seconds=30), sample
    finally:
        torch.set_num_threads(prev)


def test_adapt_separate_copy_and_reproduce(trial):
    api, parent, old, pairs, opts, _ = trial
    frozen = {k: v.clone() for k, v in parent.state_dict().items()}
    rng = torch.random.get_rng_state()
    model, chars = api.refine(parent, old, pairs, **opts)
    repeat, again = api.refine(parent, old, pairs, **opts)
    assert tuple(model.lookup) == chars == again and set(chars) > set(parent.lookup)
    assert not model.training and torch.equal(rng, torch.random.get_rng_state())
    assert all(torch.equal(frozen[k], v) for k, v in parent.state_dict().items())
    assert not torch.equal(model.project.weight, parent.project.weight)
    assert all(torch.equal(repeat.state_dict()[k], v) for k, v in model.state_dict().items())
    assert len(model.predict([r for r, _ in pairs[0]])) == 2


def test_reject_collapsed_inputs_and_missing_supervision(trial):
    api, parent, old, pairs, opts, sample = trial
    with pytest.raises(ValueError, match="duplicate_span_input"):
        api.refine(parent, old + [sample("面板第1路"), sample("面板第2路")], pairs, **opts)
    with pytest.raises(ValueError, match="missing_span_class"):
        api.refine(parent, old[:2], pairs, **opts)
    for left, right in [
        pairs[0][::-1],
        (sample("先动闸盒后动面板"), pairs[0][1]),
        (pairs[0][0], sample("面板和闸盒都断开")),
    ]:
        with pytest.raises(ValueError, match="invalid_span_contrast"):
            api.refine(parent, old, [(left, right)], **opts)


@pytest.mark.parametrize("bad", [dict(size=6), dict(seed=False), dict(steps=1201), dict(seconds=0)])
def test_contrast_bounds(trial, bad):
    api, parent, old, pairs, opts, _ = trial
    with pytest.raises(ValueError, match="invalid_span_contrast_limits"):
        api.refine(parent, old, pairs, **(opts | bad))


def test_deadline_and_eval_required(trial, monkeypatch):
    api, parent, old, pairs, opts, _ = trial
    with pytest.raises(ValueError, match="frozen_span_parent_required"):
        api.refine(parent.train(), old, pairs, **opts)
    import types

    times = iter([1, 60])
    monkeypatch.setattr(api, "time", types.SimpleNamespace(monotonic=lambda: next(times)))
    with pytest.raises(TimeoutError, match="span_contrast_deadline"):
        api.refine(parent.eval(), old, pairs, **opts)
