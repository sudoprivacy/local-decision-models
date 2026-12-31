"""Bounded offline adaptation of a frozen per-mention location reviewer.

Train the same model shape on matched in-room / remote examples, with
distillation on the original training distribution. Never use a correction
as an instruction to authorize, select, or restore an action.
"""

from __future__ import annotations

import random
import time
from collections import Counter

import home_base_place_targets as place
import home_base_target_spans as spans
import torch
from torch.nn import functional as F

VERSION = "home.place.contrasts.v1"


def _paired(examples, pairs, *, unnamed=False):
    if type(unnamed) is not bool:
        raise ValueError("invalid_place_mode")
    if not examples or not pairs or len(examples) + 2 * len(pairs) > spans.MAX_ROWS:
        raise ValueError("invalid_contrast_size")
    seen = set()

    def convert(item):
        row, tags, whole = item
        targets = place.labels(row, tags, whole)
        if row.sequence.symbols in seen:
            raise ValueError("duplicate_place_example")
        seen.add(row.sequence.symbols)
        return row, targets

    old = [convert(x) for x in examples]
    if {v for _, y in old for v in y if v != place._IGNORE} != {place.HERE, place.OTHER, place.EXCLUDED}:
        raise ValueError("incomplete_place_replay")
    new = []
    for local, remote in pairs:
        left, right = convert(local), convert(remote)
        if unnamed:
            # Only the end token is labelled for a request with no device mention.
            valid = all(
                not row.positions and place._DEVICE not in row.sequence.symbols for row, _ in (left, right)
            )
        else:
            valid = bool(local[1]) and len(local[1]) == len(remote[1]) and place.OTHER in remote[1]
        if not valid or local[2] != place.HERE or remote[2] != place.OTHER:
            raise ValueError("invalid_place_contrast")
        new.append((left, right))
    return old, new


def _initialize(parent, chars):
    """Extend vocabulary without moving any learned symbol to the wrong index."""
    model = spans.Tagger(chars)
    model.context.load_state_dict(parent.context.state_dict())
    model.project.load_state_dict(parent.project.state_dict())
    with torch.no_grad():
        prior = parent.embed.weight
        ids = list(range(spans.FIRST)) + [parent.lookup.get(ch, spans.UNKNOWN) for ch in chars]
        model.embed.weight.copy_(prior[ids])
    return model


def _rare_rows(model, replay, paired):
    """Choose trainable embeddings by document frequency, without any runtime rule."""
    common = Counter(ch for row, _ in replay for ch in set(row.sequence.symbols))
    changed = Counter()
    for (left, _), (right, _) in paired:
        changed.update(set(left.sequence.symbols) ^ set(right.sequence.symbols))
    keep = torch.zeros_like(model.embed.weight[:, :1], dtype=torch.bool)
    for ch, idx in model.lookup.items():
        if common[ch] * 100 < len(replay) and changed[ch] * 50 >= len(paired):
            keep[idx] = True
    if not keep.any():
        raise ValueError("no_contrasting_embeddings")
    return keep


def _check_parent(parent):
    if (
        type(parent) is not spans.Tagger
        or parent.training
        or parent.lookup != spans.table(tuple(parent.lookup))
    ):
        raise ValueError("frozen_place_parent_required")


def audit_pairs(reference, candidate, pairs):
    """Compare room scope only on paired, explicitly labelled synthetic requests.

    Each tuple supplies (room, local text, nonlocal text). The mentions must
    agree in order. Treat every named object as a potential target. Distinct
    spellings that encode identically cannot count as independent examples.
    """
    before, after = _outcomes(reference, candidate, pairs)
    return _pair_report(before, after)


def audit_unnamed(reference, candidate, pairs):
    """Measure only the global place decision on inputs without a registered device name.

    A local result says nothing about which lights the user means. Measure
    target membership, omissions and the complete plan independently.
    """
    before, after = _outcomes(reference, candidate, pairs, unnamed=True)
    return _pair_report(before, after)


def _outcomes(reference, candidate, pairs, *, unnamed=False):
    from home_base_review_compare import _panel

    from ldm.home_base import _reference_spans

    _panel(reference)
    _panel(candidate)
    rows, checks, seen = [], [], set()
    for room, local, other in pairs:
        if len(rows) + 2 > spans.MAX_ROWS:
            raise ValueError("invalid_contrast_size")
        targets = None
        for text in (local, other):
            row = place.encode(room, text)
            names = tuple(device.name for _, _, device in _reference_spans(room.devices, text))
            if bool(names) == unnamed or (targets is not None and names != targets):
                raise ValueError("different_place_targets")
            if row.sequence.symbols in seen:
                raise ValueError("duplicate_place_example")
            targets = names
            rows.append(row)
            checks.append((room, text, names))
            seen.add(row.sequence.symbols)
    if not rows:
        raise ValueError("invalid_contrast_size")

    def outcomes(panel):
        for start in range(0, len(rows), spans.MAX_BATCH):
            batch = rows[start : start + spans.MAX_BATCH]
            ballots = [place.predict(net, batch) for net in panel]
            for i, votes in enumerate(zip(*ballots, strict=True), start=start):
                room, text, names = checks[i]
                yield place.in_scope(room, text, place.majority(votes), names)

    return list(outcomes(reference)), list(outcomes(candidate))


def _pair_report(before, after):
    def report(values):
        return dict(
            local_passed=sum(values[::2]),
            remote_passed=sum(values[1::2]),
            both_correct=sum(a and not b for a, b in zip(values[::2], values[1::2], strict=True)),
        )

    return dict(
        pairs=len(before) // 2,
        reference=report(before),
        candidate=report(after),
        lost_local=sum(before[i] and not after[i] for i in range(0, len(before), 2)),
        new_remote=sum(not before[i] and after[i] for i in range(1, len(before), 2)),
    )


def audit_suffixes(reference, candidate, cases):
    """Check explicitly labelled (room, local, remote, neutral suffix) groups.

    A human or generator supplies the semantic equivalence. Check that appending
    the suffix cannot move registered references, including across the join.
    Count both version changes and within-version changes on the same inputs.
    """
    from ldm.home_base import _reference_spans

    def expanded():
        for room, local, remote, tail in cases:
            if type(tail) is not str or not tail.strip():
                raise ValueError("invalid_place_suffix")
            for text in (local, remote):
                a = place.encode(room, text).sequence.symbols
                b = place.encode(room, text + tail).sequence.symbols
                if (
                    b[: len(a)] != a
                    or place._ROOM in b[len(a) :]
                    or _reference_spans(room.devices, text) != _reference_spans(room.devices, text + tail)
                ):
                    raise ValueError("changed_place_reference")
            yield room, local, remote
            yield room, local + tail, remote + tail

    before, after = _outcomes(reference, candidate, expanded())

    def split(values):
        return (
            [v for i, v in enumerate(values) if i % 4 < 2],
            [v for i, v in enumerate(values) if i % 4 >= 2],
        )

    old_plain, old_tail = split(before)
    new_plain, new_tail = split(after)
    return dict(
        plain=_pair_report(old_plain, new_plain),
        extended=_pair_report(old_tail, new_tail),
        reference_effect=_pair_report(old_plain, old_tail),
        candidate_effect=_pair_report(new_plain, new_tail),
    )


def interpolate(parent, adapted, *, fraction):
    """Export one fixed reviewer between a verified parent and its full adaptation.

    The caller must verify training lineage separately. Align learned symbols
    before interpolating the entire network, including recurrent parameters.
    A zero fraction restores the exact parent vocabulary as well as its weights.
    """
    from home_base_span_replay import _check_weights

    _check_parent(parent)
    _check_parent(adapted)
    if type(fraction) not in (float, int) or not 0 <= fraction <= 1:
        raise ValueError("invalid_place_fraction")
    if not parent.lookup.keys() <= adapted.lookup.keys():
        raise ValueError("missing_parent_symbols")
    old = _check_weights(parent.state_dict(), tuple(parent.lookup))
    new = _check_weights(adapted.state_dict(), tuple(adapted.lookup))
    if fraction == 0:
        return old
    if fraction == 1:
        return new
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        aligned = _initialize(old, tuple(new.lookup))
        target = new.state_dict()
        for key, value in aligned.state_dict().items():
            value.lerp_(target[key], fraction)
            if not torch.isfinite(value).all():
                raise ValueError("invalid_place_weights")
    return aligned.eval()


def project_embeddings(parent, adapted, *, embedding_chars, fraction):
    """Export part of an embedding-only update without copying unrelated new symbols.

    The selected rows are addressed by character, not by possibly renumbered
    token ID. The result is an ordinary reviewer with no runtime selection.
    """
    _check_parent(parent)
    _check_parent(adapted)
    spans.table(embedding_chars)
    if (
        type(fraction) not in (float, int)
        or not 0 < fraction <= 1
        or not embedding_chars
        or not set(embedding_chars).union(parent.lookup) <= adapted.lookup.keys()
    ):
        raise ValueError("invalid_embedding_projection")
    chars = tuple(sorted(set(parent.lookup).union(embedding_chars)))
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        model = _initialize(parent, chars)
        for source in (parent, adapted):
            weights = source.state_dict()
            for key, original in model.state_dict().items():
                actual = weights[key]
                if (
                    actual.device.type != "cpu"
                    or actual.dtype != original.dtype
                    or not torch.isfinite(actual).all()
                ):
                    raise ValueError("invalid_place_weights")
                if key == "embed.weight":
                    if actual.shape != (spans.FIRST + len(source.lookup), original.shape[1]):
                        raise ValueError("invalid_place_weights")
                    actual, original = actual[: spans.FIRST], original[: spans.FIRST]
                if not torch.equal(actual, original):
                    raise ValueError("not_embedding_only")
        for ch in embedding_chars:
            row = model.embed.weight[model.lookup[ch]]
            row.lerp_(adapted.embed.weight[adapted.lookup[ch]], fraction)
            if not torch.isfinite(row).all():
                raise ValueError("invalid_place_weights")
    return model.eval()


def combine_updates(parent, full, embeddings, *, full_weight, embedding_weight):
    """Add an embedding-only delta on shared parent rows to a fixed interpolation.

    Both adaptations must originate from the same verified parent. No new
    vocabulary from the embedding-only branch can enter the exported model.
    """
    from home_base_span_replay import _check_weights

    base = interpolate(parent, full, fraction=full_weight)
    _check_parent(embeddings)
    # Projection also checks the recurrent layer, head, reserved rows and
    # parent vocabulary, even if the two branches assigned different IDs.
    rows = project_embeddings(parent, embeddings, embedding_chars=tuple(parent.lookup), fraction=1)
    if type(embedding_weight) not in (float, int) or not 0 <= embedding_weight <= 1:
        raise ValueError("invalid_embedding_fraction")
    with torch.no_grad():
        for ch, ix in parent.lookup.items():
            delta = rows.embed.weight[rows.lookup[ch]] - parent.embed.weight[ix]
            base.embed.weight[base.lookup[ch]].add_(delta, alpha=embedding_weight)
    return _check_weights(base.state_dict(), tuple(base.lookup))


def refine(
    parent,
    examples,
    pairs,
    *,
    seed,
    steps,
    size,
    seconds,
    rare_only=False,
    embedding_chars=None,
    unnamed=False,
):
    """Distill on the original data and train on intact local/remote contrasts.

    An optional preselected subset of the contrast vocabulary restricts all
    updates to those character embeddings. No selection runs at inference.
    Use unnamed=True for a separate whole-room contrast set with no device
    mentions on either side. Replay retains the original per-mention labels.
    """
    if torch.get_num_threads() != 1:
        raise ValueError("single_cpu_thread_required")
    _check_parent(parent)
    if (
        type(rare_only) is not bool
        or any(type(x) is not int for x in (seed, steps, size, seconds))
        or not 0 <= seed < 2**31
        or not 1 <= steps <= 1200
        or not 4 <= size <= spans.MAX_BATCH
        or size % 4
        or not 1 <= seconds <= 300
    ):
        raise ValueError("invalid_contrast_limits")
    end = time.monotonic() + seconds
    replay, paired = _paired(examples, pairs, unnamed=unnamed)
    extra = spans.vocabulary([row.sequence for group in paired for row, _ in group])
    if embedding_chars is not None:
        spans.table(embedding_chars)
        if rare_only or not embedding_chars or not set(embedding_chars) <= set(extra):
            raise ValueError("invalid_embedding_selection")
        # Do not introduce indices for other previously unseen characters.
        extra = embedding_chars
    chars = tuple(sorted(set(parent.lookup).union(extra)))
    gen = random.Random(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = _initialize(parent, chars)
        limited = rare_only or embedding_chars is not None
        if limited:
            if rare_only:
                allowed = _rare_rows(model, replay, paired)
            else:
                allowed = torch.zeros_like(model.embed.weight[:, :1], dtype=torch.bool)
                allowed[[model.lookup[c] for c in embedding_chars]] = True
            model.context.requires_grad_(False)
            model.project.requires_grad_(False)
            # No weight decay: zero-gradient rows must stay bitwise unchanged.
            opt = torch.optim.Adam([model.embed.weight], lr=0.025)
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
        for _ in range(steps):
            if time.monotonic() >= end:
                raise TimeoutError("place_refine_deadline")
            old = gen.choices(replay, k=size // 2)
            rows = old + [x for pair in gen.choices(paired, k=size // 4) for x in pair]
            inputs, lengths = place._batch([r for r, _ in rows], model.lookup)
            labels = torch.tensor(
                [list(y) + [place._IGNORE] * (inputs.shape[1] - len(y)) for _, y in rows],
                device="cpu",
            )
            logits = model(inputs, lengths)
            loss = F.cross_entropy(logits.transpose(1, 2), labels, ignore_index=place._IGNORE)
            with torch.no_grad():
                teacher = parent(*place._batch([r for r, _ in old], parent.lookup))
            mask = labels[: len(old), : teacher.size(1)] != place._IGNORE
            old_logits = logits[: len(old), : teacher.size(1)][mask]
            loss = loss + F.kl_div(
                F.log_softmax(old_logits, dim=-1), F.softmax(teacher[mask], dim=-1), reduction="batchmean"
            )
            if not torch.isfinite(loss):
                raise ValueError("invalid_contrast_loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if limited:
                model.embed.weight.grad.masked_fill_(~allowed, 0)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        if time.monotonic() >= end:
            raise TimeoutError("place_refine_deadline")
    return model.eval(), chars
