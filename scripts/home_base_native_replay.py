"""Replay a frozen three-question probe. No gateway, serving or scheduling API."""

import base64
import hashlib
import sys
from dataclasses import dataclass

import home_base_pair_parallel as pair
import home_base_parallel_readout as learned
import torch


@dataclass(frozen=True)
class Comparison:
    native: pair.Vote
    trained: pair.Vote
    batch_ms: int


def checked(room, text, record, *, width):
    """Read the input to the language head for the final token of each question."""
    if (
        type(record) is not dict
        or set(record) != {"digest", "readout", "scores", "size"}
        or type(width) is not int
        or not 1 <= width <= learned.linear.MAX_WIDTH
        or type(record["size"]) is not int
        or record["size"] != width
        or type(record["readout"]) is not str
        or len(record["readout"]) != width * 8
        or sys.byteorder != "little"
    ):
        raise ValueError("invalid_parallel_record")
    vote = pair.decode(room, text, record["scores"], shifted=False)
    if len({r["ms"] for r in record["scores"]}) != 1:
        raise ValueError("inconsistent_parallel_timing")
    raw = base64.b64decode(record["readout"], validate=True)
    if len(raw) != 6 * width or hashlib.sha256(raw).hexdigest() != record["digest"]:
        raise ValueError("invalid_parallel_bytes")
    x = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(3, width)
    if not x.isfinite().all():
        raise ValueError("nonfinite_parallel_row")
    return vote, x


def compare(samples, model, *, contract):
    """Verify the caller-pinned archive separately. A row digest checks corruption only."""
    if type(model) is not learned.Model:
        raise ValueError("expected_parallel_model")
    rows = []
    baseline = []
    for room, text, record in samples:
        if len(rows) >= learned.linear.MAX_ROWS:
            raise ValueError("too_many_parallel_rows")
        vote, x = checked(room, text, record, width=model.route.center.numel())
        rows.append(x)
        baseline.append((vote, record["scores"][0]["ms"]))
    if not rows:
        raise ValueError("missing_parallel_rows")
    outputs = model.predict(torch.stack(rows), contract=contract)
    return [Comparison(v, new, t) for (v, t), new in zip(baseline, outputs, strict=True)]
