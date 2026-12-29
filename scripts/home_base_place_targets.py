"""Offline room scope at each mention and across the entire request.

The local head only withholds proposed plans. Its three labels refer to
location, not to device operations, readiness or permissions.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass

import home_base_room_spans as place
import home_base_target_spans as spans
import torch

VERSION = "home.place.targets.v1"
HERE, OTHER, EXCLUDED = range(3)
# Use disjoint reserved IDs instead of teaching the model product-name bias.
_DEVICE, _ROOM, _END = 5, 6, 7
_IGNORE = -100


@dataclass(frozen=True, repr=False)
class Example:
    sequence: spans.Row
    positions: tuple[int, ...]


def encode(room, text):
    """Preserve all context outside registered names, including trailing corrections."""
    row = place.encode(room, text)
    positions = tuple(i for i, x in enumerate(row.symbols) if spans._known(x))
    ids = tuple(_DEVICE if spans._known(x) else _ROOM if x == place.MARKER else x for x in row.symbols)
    return Example(spans.Row(ids, row.offsets), positions)


def _batch(rows, lookup):
    ids, lengths = spans.batch([r.sequence for r in rows], lookup)
    ids = torch.nn.functional.pad(ids, (0, 1), value=spans.PAD)
    ids[torch.arange(len(rows)), lengths] = _END
    return ids, lengths + 1


def labels(row, mentions, overall):
    """EXCLUDED is an expressly excluded other place, not an unresolved target."""
    if (
        type(row) is not Example
        or type(mentions) is not tuple
        or len(mentions) != len(row.positions)
        or any(type(v) is not int or v not in (HERE, OTHER, EXCLUDED) for v in mentions)
        or type(overall) is not int
        or overall not in (HERE, OTHER)
        or (OTHER in mentions and overall != OTHER)
    ):
        raise ValueError("invalid_place_supervision")
    targets = [_IGNORE] * len(row.sequence.symbols) + [overall]
    for idx, y in zip(row.positions, mentions, strict=True):
        targets[idx] = y
    return tuple(targets)


def _vote(tensor):
    if not torch.isfinite(tensor).all().item():
        raise ValueError("invalid_place_scores")
    high, code = tensor.max(dim=1)
    tied = (tensor == high[:, None]).sum(dim=1) != 1
    return tuple(code.masked_fill(tied, OTHER).tolist())


@torch.inference_mode()
def predict(model, rows):
    """Report ordered mention votes and one independent whole-turn vote per row."""
    if type(model) is not spans.Tagger or model.training:
        raise ValueError("expected_frozen_place_model")
    values = model(*_batch(rows, model.lookup))
    return [
        _vote(v[[*row.positions, len(row.sequence.symbols)]]) for v, row in zip(values, rows, strict=True)
    ]


def majority(ballots):
    """Keep each mention separate. With three different votes, mark it unresolved."""
    if type(ballots) is not tuple or len(ballots) != 3:
        raise ValueError("expected_three_place_votes")
    for ballot in ballots:
        local(ballot)
    output = []
    for a, b, c in zip(*ballots, strict=True):
        output.append(a if a == b or a == c else b if b == c else OTHER)
    return tuple(output)


def local(votes):
    """The global tag must be local. Any unresolved mention vetoes the entire request."""
    if type(votes) is not tuple or not votes or any(type(v) is not int or v not in (0, 1, 2) for v in votes):
        raise ValueError("invalid_place_vote")
    return votes[-1] == HERE and OTHER not in votes


def fit(examples, *, seed, steps, size, seconds):
    if torch.get_num_threads() != 1:
        raise ValueError("single_cpu_thread_required")
    if (
        not 1 <= len(examples) <= spans.MAX_ROWS
        or any(type(n) is not int for n in (seed, steps, size, seconds))
        or not 0 <= seed < 2**31
        or not 1 <= steps <= 1200
        or not 1 <= size <= spans.MAX_BATCH
        or not 1 <= seconds <= 300
    ):
        raise ValueError("invalid_training_limits")
    deadline = time.monotonic() + seconds
    data = [(row, labels(row, marks, whole)) for row, marks, whole in examples]
    if {v for _, y in data for v in y if v != _IGNORE} != {HERE, OTHER, EXCLUDED}:
        raise ValueError("incomplete_location_examples")
    chars = spans.vocabulary([r.sequence for r, _ in data])
    generator = random.Random(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = spans.Tagger(chars)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        for _ in range(steps):
            if time.monotonic() >= deadline:
                raise TimeoutError("training_deadline")
            sample = generator.choices(data, k=size)
            x, lengths = _batch([r for r, _ in sample], model.lookup)
            targets = torch.tensor(
                [list(y) + [_IGNORE] * (x.size(1) - len(y)) for _, y in sample],
                device="cpu",
            )
            x.masked_fill_((x >= spans.FIRST) & (torch.rand(x.shape, device="cpu") < 0.08), spans.UNKNOWN)
            logits = model(x, lengths)
            loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), targets, ignore_index=_IGNORE)
            if not torch.isfinite(loss):
                raise ValueError("invalid_place_loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        if time.monotonic() >= deadline:
            raise TimeoutError("training_deadline")
    return model.eval(), chars


def restore(path, *, digest, design, chars):
    """A span or omission head has the same dimensions, but is not interchangeable."""
    from pathlib import Path

    from home_base_prepare import encoded, private_path, sha
    from home_base_span_replay import _check_weights
    from safetensors import safe_open

    spans.table(chars)
    if type(design) is not str or len(design) != 64 or any(c not in "0123456789abcdef" for c in design):
        raise ValueError("invalid_place_design")
    path = private_path(Path(path))
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= 1_600_000:
        raise ValueError("invalid_place_path")
    if sha(path.read_bytes()) != digest:
        raise ValueError("place_digest_mismatch")
    expected = dict(version=VERSION, design=design, vocab=sha(encoded(chars)))
    with safe_open(path, framework="pt", device="cpu") as fp:
        if fp.metadata() != expected:
            raise ValueError("place_metadata_mismatch")
        model = _check_weights({k: fp.get_tensor(k) for k in fp.keys()}, chars)
    if sha(path.read_bytes()) != digest:
        raise ValueError("place_file_changed")
    return model


def in_scope(room, text, votes, targets):
    """An excluded location cannot be the sole reference for an active target."""
    from ldm.home_base import _reference_spans

    refs = _reference_spans(room.devices, text)
    if type(votes) is not tuple or len(votes) != len(refs) + 1:
        raise ValueError("wrong_location_count")
    if not local(votes):
        return False
    active = set(targets)
    excluded = set()
    addressed = set()
    for (_, _, device), tag in zip(refs, votes[:-1], strict=True):
        (excluded if tag == EXCLUDED else addressed).add(device.name)
    return not (active & (excluded - addressed))
