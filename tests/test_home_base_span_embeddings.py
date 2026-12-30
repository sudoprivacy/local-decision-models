"""Offline checks of selective training and conservative embedding calibration."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ldm import home_base as h


@pytest.fixture
def task(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_span_embeddings as api

    s = api.sp
    room = h.Room("样板间", (h.Device("台灯", "lamp"), h.Device("顶灯", "lamp")))

    def row(t, name=None, tag=s.EXTRA):
        start = t.index(name) if name else 0
        return s.encode(room, t), ([(start, start + len(name), tag)] if name else [])

    prev = [row("打开台灯"), row("也请关上水泵", "水泵"), row("开床头柜旁的顶灯", "床头柜", s.CONTEXT)]
    a = "台灯设为四成，顶灯别动"
    pairs = [(row(a), row(a + "，还要开钟", "钟"))]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(551)
        parent = s.Tagger(s.vocabulary([r for r, _ in prev])).eval()
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield api, parent, prev, pairs, dict(seed=61, steps=3, size=8, seconds=30), row
    finally:
        torch.set_num_threads(threads)


def test_only_new_training_characters_can_change(task):
    api, p, old, pairs, opts, row = task
    before = deepcopy(p.state_dict())
    rng = torch.random.get_rng_state()
    trained, chars = api.refine(p, old, pairs, **opts)
    again, _ = api.refine(p, old, pairs, **opts)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert "钟" in chars and "钟" not in p.lookup
    assert not trained.training and all(not a.requires_grad for a in trained.parameters())
    assert all(torch.equal(v, before[n]) for n, v in p.state_dict().items())
    assert all(torch.equal(v, again.state_dict()[n]) for n, v in trained.state_dict().items())
    assert all(torch.equal(v, trained.state_dict()[n]) for n, v in before.items() if n != "embed.weight")
    assert torch.equal(trained.embed.weight[: api.sp.FIRST], p.embed.weight[: api.sp.FIRST])
    assert torch.equal(trained.embed.weight[trained.lookup["水"]], p.embed.weight[p.lookup["水"]])
    assert not torch.equal(trained.embed.weight[trained.lookup["钟"]], p.embed.weight[api.sp.UNKNOWN])
    saved, changed = api.calibrate(p, trained, pairs, percent=50, min_errors=3)
    assert changed == 0 and not saved.training
    wave = trained.lookup["钟"]
    assert torch.equal(
        saved.embed.weight[wave], torch.lerp(p.embed.weight[api.sp.UNKNOWN], trained.embed.weight[wave], 0.5)
    )
    assert all(
        torch.equal(saved.embed.weight[saved.lookup[c]], p.embed.weight[k]) for c, k in p.lookup.items()
    )


@pytest.mark.parametrize("opts", [dict(seed=False), dict(size=6), dict(steps=1201), dict(seconds=0)])
def test_bounds(task, opts):
    api, p, old, pairs, kw, _ = task
    with pytest.raises(ValueError, match="limits"):
        api.refine(p, old, pairs, **(kw | opts))


def test_reject_unpaired_or_unfrozen(task, monkeypatch):
    api, p, old, pairs, kw, _ = task
    with pytest.raises(ValueError, match="invalid_span_contrast"):
        api.refine(p, old, [pairs[0][::-1]], **kw)
    with pytest.raises(ValueError, match="frozen_span_parent"):
        api.refine(p.train(), old, pairs, **kw)
    times = iter([1, 32])
    monkeypatch.setattr(api, "time", SimpleNamespace(monotonic=lambda: next(times)))
    with pytest.raises(TimeoutError):
        api.refine(p.eval(), old, pairs, **kw)


@pytest.mark.parametrize(
    "params", [dict(percent=0), dict(percent=101), dict(percent=True), dict(min_errors=0)]
)
def test_bad_calibration_limits(task, params):
    api, p, _, pairs, _, _ = task
    with pytest.raises(ValueError, match="calibration_limits"):
        api.calibrate(p, p, pairs, **(dict(percent=50, min_errors=1) | params))


def test_reject_runtime_change_and_overlap(task):
    api, p, old, pairs, opts, _ = task
    trained, _ = api.refine(p, old, pairs, **opts)
    kw = dict(percent=80, min_errors=1)
    with pytest.raises(ValueError, match="separate_clean"):
        api.calibrate(p, trained, pairs, protected=[pairs[0][0][0]], **kw)
    with pytest.raises(ValueError, match="calibration_pair"):
        api.calibrate(p, trained, [pairs[0][::-1]], **kw)
    for key in ["embed.weight", "project.weight", "context.weight_hh_l0"]:
        bad = deepcopy(trained)
        bad.state_dict()[key][0, 0] += 1
        with pytest.raises(ValueError, match="nonlexical"):
            api.calibrate(p, bad, pairs, **kw)


def test_rollback_unique_or_reject(task, monkeypatch):
    api, p, old, pairs, opts, row = task
    trained, _ = api.refine(p, old, pairs, **opts)
    kw = dict(percent=70, min_errors=1)
    sample = row("台灯的钟和亮度")[0]
    rare = "钟"

    def predict(self, rows):
        def changed(ch):
            return ch in self.lookup and not torch.equal(
                self.embed.weight[self.lookup[ch]], p.embed.weight[api.sp.UNKNOWN]
            )

        return [((0, 1),) if r == sample and changed(rare) else () for r in rows]

    monkeypatch.setattr(api.sp.Tagger, "predict", predict)
    out, n = api.calibrate(p, trained, pairs, protected=[sample], **kw)
    assert n == 1 and not out.predict([sample])[0]
    assert trained.predict([sample])[0]
    assert torch.equal(out.embed.weight[out.lookup[rare]], p.embed.weight[api.sp.UNKNOWN])
    monkeypatch.setattr(
        api.sp.Tagger,
        "predict",
        lambda self, rows: [((0, 1),) if r == sample and "钟" in self.lookup else () for r in rows],
    )
    with pytest.raises(ValueError, match="ambiguous"):
        api.calibrate(p, trained, pairs, protected=[sample], **kw)
