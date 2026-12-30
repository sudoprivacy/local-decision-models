"""Check synthetic status families without any device or provider connection."""

import itertools
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from ldm import home_base as h


@pytest.fixture
def sample(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_span_groups as train

    sp = train.spans
    rm = h.Room("小厅", (h.Device("台灯", "lamp"),))

    def row(text):
        return sp.encode(rm, text)

    def family(names):
        rows = []
        for state in itertools.product((sp.EXTRA, sp.CONTEXT), repeat=len(names)):
            text = "打开台灯。"
            marks = []
            for name, label in zip(names, state, strict=True):
                text += "启动" if label == sp.EXTRA else "取消启动"
                start = len(text)
                text += name
                marks.append((start, len(text), label))
                text += "。"
            rows.append((row(text), marks))
        return rows

    old = [
        (row("台灯亮起来"), []),
        (row("启动风扇"), [(2, 4, sp.EXTRA)]),
        (row("风扇旁边"), [(0, 2, sp.CONTEXT)]),
    ]
    return train, old, [family(["音箱"]), family(["循环扇", "烤炉"])], [row("夜间开台灯")]


def test_match_each_name_after_a_variable_length_edit(sample):
    train, old, groups, held = sample
    _, matched = train._prepare(old, groups, held)
    for (records, edges), count in zip(matched, [2, 10], strict=True):
        assert len(edges) == count
        for a, i, b, j in edges:
            left, y = records[a]
            right, z = records[b]
            assert left.symbols[i] == right.symbols[j]
            assert y[i] == train.spans.EXTRA and z[j] == train.spans.CONTEXT
    assert any(i != j for a, i, b, j in matched[1][1])


@pytest.mark.parametrize(
    "fault", ["same", "swap", "role", "offset", "overlap", "duplicate", "partial", "held", "old", "none"]
)
def test_bad_groups_are_rejected(sample, fault):
    train, old, groups, held = sample
    rows = groups[1]
    row, marks = rows[0]
    if fault == "same":
        rows[0] = rows[1]
    elif fault == "swap":
        symbols = list(row.symbols)
        i = row.offsets.index((marks[0][0], marks[0][0] + 1))
        symbols[i] = "流"
        rows[0] = (replace(row, symbols=tuple(symbols)), marks)
    elif fault == "role":
        marks.pop()
    elif fault == "offset":
        rows[0] = (replace(row, offsets=((1, 2),) + row.offsets[1:]), marks)
    elif fault == "overlap":
        marks[0] = (2, 4, 1)
    elif fault == "duplicate":
        groups.append(groups[0])
    elif fault == "partial":
        rows.pop()
    elif fault == "held":
        held.append(row)
    elif fault == "old":
        held.append(old[1][0])
    else:
        held = []
    with pytest.raises(ValueError):
        train._prepare(old, groups, held)


def test_aligned_log_odds_ignore_padding_and_reverse_when_swapped(sample):
    train, *_ = sample
    x = torch.zeros(2, 5, 3)
    x[0, 1, 1] = 3
    x[1, 2, 2] = 3
    edge = [(0, 1, 1, 2)]
    best = train._contrast(x, edge)
    assert best < train._contrast(x, [(1, 2, 0, 1)])
    x[:, 4, 1] = 999
    assert train._contrast(x, edge) == best
    x.requires_grad_(True)
    train._contrast(x, edge).backward()
    assert x.grad[0, 1, 1] < 0 < x.grad[1, 2, 1] and not x.grad[:, 4].any()


@pytest.mark.parametrize("size", [6, 8, 16, False])
def test_frozen_parent_and_local_seed(sample, size):
    train, old, groups, held = sample
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1)
            parent = train.spans.Tagger(train.spans.vocabulary([r for r, _ in old])).eval()
        before = [v.clone() for v in parent.parameters()]
        state = torch.get_rng_state()
        opts = dict(held=held, seed=15, steps=3, size=size, seconds=10)
        if size in (6, False):
            with pytest.raises(ValueError, match="invalid_limits"):
                train.refine(parent, old, groups, **opts)
            return
        a, chars = train.refine(parent, old, groups, **opts)
        b, vocab = train.refine(parent, old, groups, **opts)
        assert chars == vocab and set(chars) > set(parent.lookup)
        assert not a.training and not b.training
        assert torch.equal(state, torch.get_rng_state())
        assert all(torch.equal(x, y) for x, y in zip(before, parent.parameters(), strict=True))
        assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters(), strict=True))
        assert a.predict(held) == b.predict(held)
    finally:
        torch.set_num_threads(threads)
