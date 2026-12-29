"""Offline replay training preserves the parent and cannot learn from padding."""

from pathlib import Path

import pytest
import torch

from ldm import home_base as h


@pytest.fixture
def trial(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_span_continue as train
    import home_base_target_spans as spans

    room = h.Room("演练间", (h.Device("壁灯", "lamp"),))
    old = [
        (spans.encode(room, "开壁灯"), []),
        (spans.encode(room, "开壁灯和小风扇"), [(4, 7, spans.EXTRA)]),
        (spans.encode(room, "小风扇旁的壁灯打开"), [(0, 3, spans.CONTEXT)]),
    ]
    additional = [
        (spans.encode(room, "关壁灯和冷风扇"), [(4, 7, spans.EXTRA)]),
        (spans.encode(room, "冷风扇右方的壁灯关了"), [(0, 3, spans.CONTEXT)]),
    ]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(73)
        parent = spans.Tagger(spans.vocabulary([r for r, _ in old])).eval()
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield train, parent, old, additional, dict(size=5, steps=2, seed=43, seconds=20)
    finally:
        torch.set_num_threads(threads)


def test_fit_starts_from_parent_but_keeps_parent_unchanged(trial):
    train, parent, old, more, opts = trial
    import home_base_target_spans as spans

    before = {key: value.clone() for key, value in parent.state_dict().items()}
    chars = spans.vocabulary([row for row, _ in old + more])
    twin = train._copy(parent, chars)
    rows = [row for row, _ in more + old]
    assert torch.equal(parent(*train.batch(rows, parent.lookup)), twin(*train.batch(rows, twin.lookup)))
    rng = torch.random.get_rng_state()
    first, table = train.continue_fit(parent, old, more, **opts)
    second, table2 = train.continue_fit(parent, old, more, **opts)
    assert not first.training and table2 == table == chars
    assert torch.equal(rng, torch.random.get_rng_state())
    for key, data in parent.state_dict().items():
        assert torch.equal(data, before[key]) and torch.equal(first.state_dict()[key], second.state_dict()[key])
    assert all(p.grad is None for p in parent.parameters())
    assert not torch.equal(first.project.weight, parent.project.weight)


def test_only_correct_old_tokens_anchor_the_gradient(trial):
    train, *_ = trial
    teacher = torch.tensor([[[3.0, 2.0, 0.0]] * 3] * 2)
    targets = torch.tensor([[0, 1, -100], [0, 0, 0]])
    scores = torch.zeros_like(teacher, requires_grad=True)
    loss = train._anchor(scores, teacher, targets, torch.tensor([True, False]))
    loss.backward()
    assert loss.item() > 0
    assert torch.count_nonzero(scores.grad[0, 0])
    assert not torch.count_nonzero(scores.grad[0, 1:]) and not torch.count_nonzero(scores.grad[1])
    assert train._anchor(scores, teacher, targets.fill_(1), torch.tensor([True, False])).item() == 0


@pytest.mark.parametrize("bad", [dict(size=1), dict(steps=1201), dict(seed=True), dict(seconds=0)])
def test_bounded(trial, bad):
    train, parent, old, more, opts = trial
    with pytest.raises(ValueError, match="invalid_limits"):
        train.continue_fit(parent, old, more, **(opts | bad))


def test_requires_both_partitions_and_rejects_bad_checkpoint(trial):
    train, parent, old, more, opts = trial
    for a, b in (([], more), (old, [])):
        with pytest.raises(ValueError, match="missing_training_partition"):
            train.continue_fit(parent, a, b, **opts)
    with torch.no_grad():
        parent.project.weight[0, 0] = torch.nan
    with pytest.raises(ValueError, match="invalid_span_parent"):
        train.continue_fit(parent, old, more, **opts)
