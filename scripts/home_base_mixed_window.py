"""Offline mixed-device span review. Two fixed local context models and one frozen tagger.

Only positions with prior training errors in that direction can change. No
selected action, model draft or caller-supplied annotation enters predict().
"""

from collections import Counter
from itertools import chain
from random import Random
from time import monotonic

import home_base_target_spans as sp
import torch
from home_base_prepare import encoded, sha
from safetensors.torch import load, save
from torch import nn
from torch.nn import functional as F

VERSION = "home.mixed.window.v1"


class Window(nn.Module):
    def __init__(self, chars):
        super().__init__()
        self.lookup = sp.table(chars)
        self.emb = nn.Embedding(len(chars) + sp.FIRST, 32, padding_idx=0, device="cpu")
        self.mix = nn.Sequential(
            nn.Linear(32 * 5, 64, device="cpu"), nn.GELU(), nn.Linear(64, 2, device="cpu")
        )

    def forward(self, x):
        windows = F.pad(x, (2, 2)).unfold(1, 5, 1)
        return self.mix(self.emb(windows).flatten(-2))


def _identity(parent):
    if (
        type(parent) is not sp.Tagger
        or parent.training
        or any(
            v.device.type != "cpu" or v.dtype != torch.float32 or not v.isfinite().all()
            for v in parent.parameters()
        )
    ):
        raise ValueError("expected_frozen_detector")
    return sha(encoded([VERSION, sorted(parent.lookup.items()), sha(save(parent.state_dict()))]))


def _positions(row, hits):
    return [int(any(a <= s < b for a, b in hits)) for s, _ in row.offsets]


def _support(parent, examples, lookup):
    counts = [Counter(), Counter()]
    for i in range(0, len(examples), 48):
        group = examples[i : i + 48]
        guesses = parent.predict([r for r, _ in group])
        for (r, labels), hits in zip(group, guesses, strict=True):
            for ch, label, guess in zip(r.symbols, labels, _positions(r, hits), strict=True):
                truth = int(label == sp.EXTRA)
                if type(ch) is str and guess != truth:
                    counts[truth][lookup[ch]] += 1
    support = torch.zeros((len(lookup) + sp.FIRST, 2), dtype=torch.bool, device="cpu")
    for y, items in enumerate(counts):
        for index, n in items.items():
            support[index, y] = n >= 4
    return support


def _train(chars, old, pairs, seed, steps, end):
    rng = Random(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        net = Window(chars)
        opt = torch.optim.AdamW(net.parameters(), lr=0.005)
        for _ in range(steps):
            if monotonic() >= end:
                raise TimeoutError("mixed_window_deadline")
            rows = rng.choices(old, k=12) + [k for pair in rng.choices(pairs, k=18) for k in pair]
            ids, _ = sp.batch([x for x, _ in rows], net.lookup)
            targets = torch.tensor(
                [[int(v == sp.EXTRA) for v in y] + [-100] * (ids.shape[1] - len(y)) for _, y in rows],
                device="cpu",
            )
            ids.masked_fill_(
                (ids >= sp.FIRST) & (torch.rand_like(ids, dtype=torch.float32) < 0.04), sp.UNKNOWN
            )
            opt.zero_grad(set_to_none=True)
            logits = net(ids)
            loss = F.cross_entropy(logits.transpose(1, 2), targets, weight=logits.new_tensor([1.0, 3.0]))
            if not loss.isfinite():
                raise ValueError("invalid_window_loss")
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
    return net.eval()


def fit(parent, replay, pairs, *, seeds, steps, seconds):
    """Fit and seal independent initializations. Training examples stay private."""
    if (
        torch.get_num_threads() != 1
        or type(seeds) is not tuple
        or len(seeds) != 2
        or any(type(s) is not int or not 0 <= s < 2**31 for s in seeds)
        or seeds[0] == seeds[1]
        or type(steps) is not int
        or not 1 <= steps <= 1200
        or type(seconds) is not int
        or not 1 <= seconds <= 180
    ):
        raise ValueError("invalid_mixed_window_limits")
    end = monotonic() + seconds
    identity = _identity(parent)
    import home_base_span_contrasts as contrasts

    old, matched = contrasts._prepare(replay, pairs)
    examples = list(chain.from_iterable(matched))
    chars = sp.vocabulary([r for r, _ in examples + old])
    support = _support(parent, examples, sp.table(chars))
    design = sha(encoded([identity, seeds, steps, len(old), [(r.symbols, y) for r, y in old + examples]]))
    state = dict(
        identity=torch.tensor(list(bytes.fromhex(identity)), dtype=torch.uint8, device="cpu"),
        design=torch.tensor(list(bytes.fromhex(design)), dtype=torch.uint8, device="cpu"),
        chars=torch.tensor(list(map(ord, chars)), dtype=torch.int32, device="cpu"),
        support=support,
    )
    for i, seed in enumerate(seeds):
        net = _train(chars, old, matched, seed, steps, end)
        state.update({f"{i}.{k}": v for k, v in net.state_dict().items()})
    if monotonic() >= end:
        raise TimeoutError("mixed_window_deadline")
    raw = save(state)
    return raw, sha(raw)


def _merge(row, hits, ids, left, right, support):
    flags = _positions(row, hits)
    for j, (idx, a, b) in enumerate(zip(ids, left, right, strict=True)):
        if support[idx][1] and min(a, b) > 0.98:
            flags[j] = 1
        elif support[idx][0] and max(a, b) < 0.02:
            flags[j] = 0
    return sp.segments(row, flags)


class _Review:
    def __init__(self, parent, nets, support):
        self.parent = parent
        self.nets = nets
        self.support = support

    @torch.inference_mode()
    def predict(self, rows):
        hits = self.parent.predict(rows)
        ids, _ = sp.batch(rows, self.nets[0].lookup)
        values = [net(ids).softmax(-1)[:, :, 1] for net in self.nets]
        if any(net.training for net in self.nets) or not all(v.isfinite().all() for v in values):
            raise ValueError("invalid_window_prediction")
        out = []
        for row, prev, tokens, a, b in zip(
            rows, hits, ids.tolist(), *(v.tolist() for v in values), strict=True
        ):
            n = len(row.symbols)
            out.append(_merge(row, prev, tokens[:n], a[:n], b[:n], self.support))
        return out


def restore(parent, raw, pin):
    """The release supplies the trusted digest, independent of the checkpoint."""
    if type(raw) is not bytes or not 0 < len(raw) <= 4 * 1024 * 1024 or sha(raw) != pin:
        raise ValueError("invalid_window_checkpoint")
    state = load(raw)

    def take(key, dtype, shape):
        v = state.pop(key, None)
        if v is None or v.dtype != dtype or tuple(v.shape) != shape:
            raise ValueError("invalid_window_layout")
        return v

    if bytes(take("identity", torch.uint8, (32,)).tolist()).hex() != _identity(parent):
        raise ValueError("window_parent_mismatch")
    take("design", torch.uint8, (32,))
    n = state["chars"].numel() if "chars" in state else 0
    if not 1 <= n <= sp.MAX_VOCAB:
        raise ValueError("bad_window_character_count")
    chars = tuple(map(chr, take("chars", torch.int32, (n,)).tolist()))
    support = take("support", torch.bool, (n + sp.FIRST, 2))
    if support[: sp.FIRST].any():
        raise ValueError("reserved_window_symbol")
    nets = []
    with torch.random.fork_rng(devices=[]):
        for i in range(2):
            net = Window(chars)
            data = {k: take(f"{i}.{k}", v.dtype, tuple(v.shape)) for k, v in net.state_dict().items()}
            if not all(v.isfinite().all() for v in data.values()):
                raise ValueError("invalid_window_parameters")
            net.load_state_dict(data)
            nets.append(net.eval().requires_grad_(False))
    if state or all(
        torch.equal(a, b) for a, b in zip(nets[0].parameters(), nets[1].parameters(), strict=True)
    ):
        raise ValueError("expected_two_window_models")
    return _Review(parent, tuple(nets), support.tolist())
