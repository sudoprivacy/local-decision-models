"""Capture one private feature per existing whole-turn question in the offline 9B runtime.

The scoring hook has no access to labels. It copies the exact readout feature
from the frozen verbalizer, never alters its input, output or weights, and is
removed at the end of the batch. Never export activations in API responses.
"""

from __future__ import annotations

from contextlib import contextmanager

from home_base_turn import review_question


def _check_review(row):
    state = row["state"]
    if set(state) != {"用户原话", "房间", "点名对象"} or row != review_question(state):
        raise ValueError("invalid_review_feature")


def _capture(head, args, sizes):
    hidden, logits, meta = args
    if (
        hidden.ndim != 3
        or logits.ndim != 3
        or hidden.shape[:2] != logits.shape[:2]
        or hidden.shape[0] != len(sizes)
        or tuple(int(x) for x in meta["n_options"]) != sizes
        or [int(x) for x in meta["record_index"]] != list(range(len(sizes)))
    ):
        raise ValueError("readout_layout_changed")
    rows, columns = head._readout_positions(meta["record_index"], meta, logits.shape[1], logits.device)
    vectors = hidden[rows, columns, :].detach().float().cpu().clone()
    if vectors.shape != (len(sizes), hidden.shape[-1]) or not vectors.isfinite().all().item():
        raise ValueError("invalid_readout_feature")
    return vectors


@contextmanager
def observe(head, batch, *, reviews_only=False):
    """Yield the copied readouts in input order, only after a single forward."""
    if not 1 <= len(batch) <= 4:
        raise ValueError("invalid_feature_batch")
    for row in batch if reviews_only else batch[-1:]:
        _check_review(row)
    sizes = tuple(len(row["question"]["options"]) for row in batch)
    observed = []

    def read(module, args):
        if observed or module is not head:
            raise ValueError("unexpected_multiple_forwards")
        values = _capture(module, args, sizes)
        observed.append(values if reviews_only else values[-1:].clone())

    hook = head.register_forward_pre_hook(read)
    try:
        yield observed
        if len(observed) != 1:
            raise ValueError("missing_readout")
    finally:
        hook.remove()
