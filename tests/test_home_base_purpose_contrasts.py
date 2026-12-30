"""Matched purpose training stays offline, bounded and separated by utterance."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from ldm.home_base import Device, Room


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_purpose_contrasts as module

    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield module
    finally:
        torch.set_num_threads(before)


def example(m):
    room = Room("展厅", (Device("甲灯", "lamp"), Device("主板", "panel", (1, 2)), Device("乙灯", "lamp")))
    pair = m.Contrast(room, "闭合主板第1路", "现在闭合主板第1路", "改写“闭合主板第1路”")
    sample = [
        (m.spans.encode(room, text), i)
        for i, text in enumerate(("开甲灯", "说明怎么关乙灯", "还有热水器也要打开"))
    ]
    held = [m.spans.encode(room, "给我开甲灯")]
    vocab = m.spans.vocabulary([v for v, y in sample])
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        old = m.purpose.Purpose(vocab).eval().requires_grad_(False)
    return old, sample, [pair], dict(held=held, steps=3, size=4, seconds=15, seed=7)


def test_new_characters_copy_unknown_and_existing_logits(m):
    old, _, pairs, _ = example(m)
    rows = m._pair(pairs[0])
    chars = tuple(sorted(old.lookup.keys() | set(m.spans.vocabulary(rows))))
    new = m._student(old, chars)
    assert len(chars) > len(old.lookup)
    assert torch.equal(old(*m.spans.batch(rows, old.lookup)), new(*m.spans.batch(rows, new.lookup)))
    assert new.embed.weight.data_ptr() != old.embed.weight.data_ptr()


def test_training_keeps_parent_rng_and_inference_contract(m):
    old, replay, pairs, kw = example(m)
    frozen = {k: v.clone() for k, v in old.state_dict().items()}
    state = torch.get_rng_state()
    student, chars = m.refine(old, replay, pairs, **kw)
    assert torch.equal(state, torch.get_rng_state())
    other, other_chars = m.refine(old, replay, pairs, **kw)
    assert type(student) is m.purpose.Purpose and not student.training
    assert all(not p.requires_grad for p in student.parameters())
    assert chars == other_chars and all(
        torch.equal(v, other.state_dict()[k]) for k, v in student.state_dict().items()
    )
    assert all(torch.equal(v, frozen[k]) for k, v in old.state_dict().items())
    assert not torch.equal(student.output.weight, old.output.weight)
    assert len(student.predict(m._pair(pairs[0]))) == 2


@pytest.mark.parametrize(
    "field,value,msg",
    [
        ("operation", "操作", "missing_contrast_target"),
        ("execute", "现在断开主板第1路", "shared_operation"),
        ("language", "复述闭合主板第2路", "shared_operation"),
        ("execute", "闭合主板第1路，闭合主板第1路", "shared_operation"),
        ("language", "解释闭合主板第1路，然后开甲灯", "unmatched_contrast_targets"),
    ],
)
def test_reject_unmatched_contrast(m, field, value, msg):
    _, _, pairs, _ = example(m)
    with pytest.raises(ValueError, match=msg):
        m._pair(replace(pairs[0], **{field: value}))


@pytest.mark.parametrize(
    "case", ["channel", "name", "duplicate", "punctuation", "replay", "missing", "empty"]
)
def test_disjoint_normalized_splits(m, case):
    _, replay, pairs, kw = example(m)
    x = pairs[0]
    held = kw["held"]
    if case == "channel":
        held.append(m.spans.encode(x.room, "现在闭合主板第2路！"))
    elif case == "name":
        held.append(m.spans.encode(x.room, "开乙灯"))
    elif case == "duplicate":
        pairs.append(x)
    elif case == "punctuation":
        pairs[0] = replace(x, language=x.execute + "！")
    elif case == "replay":
        replay.append((m._pair(x)[1], 1))
    elif case == "missing":
        replay.pop()
    else:
        held.clear()
    with pytest.raises(ValueError, match="duplicate_or_held|missing_purpose|invalid_purpose_split"):
        m._prepare(replay, pairs, held)


@pytest.mark.parametrize(
    "field,value", [("seed", True), ("steps", 0), ("steps", 1201), ("size", 6), ("seconds", 301)]
)
def test_limits(m, field, value):
    old, replay, pairs, kw = example(m)
    kw[field] = value
    with pytest.raises(ValueError, match="invalid_limits"):
        m.refine(old, replay, pairs, **kw)


def test_reject_training_parent_and_timeout(m, monkeypatch):
    old, replay, pairs, kw = example(m)
    with pytest.raises(ValueError, match="invalid_purpose_parent"):
        m.refine(old.train(), replay, pairs, **kw)
    from types import SimpleNamespace

    monkeypatch.setattr(m, "time", SimpleNamespace(monotonic=iter([1.0, 999.0]).__next__))
    with pytest.raises(TimeoutError, match="training_deadline"):
        m.refine(old.eval(), replay, pairs, **kw)


def test_wrong_prior_label_cannot_displace_supervision(m):
    y = torch.tensor([0, 0, 1])
    logits = torch.tensor([[1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
    other = torch.tensor([[0.0, 4.0, 0.0]])
    different_mistake = torch.tensor([[0.0, 0.0, 8.0]])
    assert m._loss(logits, y, other) == m._loss(logits, y, different_mistake)
    assert m._loss(logits, y, other) < m._loss(logits, y, torch.tensor([[8.0, 0.0, 0.0]]))
    assert m._loss(logits, y, other) < m._loss(logits[[0, 2, 1]], y, other)
