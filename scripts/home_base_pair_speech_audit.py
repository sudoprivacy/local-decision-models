"""Train and audit an offline veto for two requested changes, never an action selector."""

from __future__ import annotations

import math
from dataclasses import replace

import home_base_pair_readout as paired
import torch
from home_base_prepare import encoded, sha
from home_base_readout import MAX_ROWS, MAX_WIDTH

VERSION = "home.pair_speech.audit.v1"
CHANNELS = ("intent", "review")
PRIMARY = "review_paired"


def channel(features, name):
    """Features are private [request, intent/review, width] copies from one forward."""
    if (
        name not in CHANNELS
        or not isinstance(features, torch.Tensor)
        or features.device.type != "cpu"
        or features.layout != torch.strided
        or not features.is_floating_point()
        or features.ndim != 3
        or features.shape[1] != len(CHANNELS)
        or not 0 < features.shape[0] <= MAX_ROWS
        or not 0 < features.shape[2] <= MAX_WIDTH
        or not features.isfinite().all().item()
    ):
        raise ValueError("invalid_pair_speech_features")
    return features[:, CHANNELS.index(name)].detach()


def contract(run_digest, name, method):
    if (
        type(run_digest) is not str
        or len(run_digest) != 64
        or any(c not in "0123456789abcdef" for c in run_digest)
        or name not in CHANNELS
        or method not in ("ordinary", "paired")
    ):
        raise ValueError("invalid_pair_speech_contract")
    return sha(encoded([VERSION, paired.VERSION, run_digest, name, method]))


def fit(features, labels, run_digest):
    """Only training examples, adjacent contrasts in either order. No test-based calibration."""
    heads = {}
    for name in CHANNELS:
        rows = channel(features, name)
        key = contract(run_digest, name, "ordinary")
        result = paired.fit(rows, labels, contract=key)
        heads[name + "_ordinary"] = result.ordinary
        heads[name + "_paired"] = replace(result.paired, contract=contract(run_digest, name, "paired"))
    return heads


def audit(both_requested, pair_proposed, margins, *, exact=None):
    """A positive margin cannot restore stopped proposals or repair wrong goals.

    The target is authorization-neutral: whether the sentence requests two
    changes now. A negative example may still have a valid single request.
    Exact double-action matches must be checked separately by the caller.
    """
    n = len(both_requested)
    if (
        not 0 < n <= MAX_ROWS
        or len(pair_proposed) != n
        or len(margins) != n
        or any(type(v) is not bool for values in (both_requested, pair_proposed) for v in values)
        or any(type(x) not in (float, int) or not math.isfinite(x) for x in margins)
    ):
        raise ValueError("invalid_pair_speech_audit")
    if exact is not None and (
        len(exact) != n
        or any(
            type(ok) is not bool or (ok and not (both and proposal))
            for ok, both, proposal in zip(exact, both_requested, pair_proposed, strict=True)
        )
    ):
        raise ValueError("invalid_pair_speech_match")

    def counts(allowed, matches=None):
        output = {
            "identified": sum(a and y for a, y in zip(allowed, both_requested, strict=True)),
            "overreach": sum(a and not y for a, y in zip(allowed, both_requested, strict=True)),
        }
        if matches is not None:
            output["exact"] = sum(a and ok for a, ok in zip(allowed, matches, strict=True))
            output["wrong_pair"] = sum(allowed) - output["exact"]
        return output

    yes = [m > 0 for m in margins]
    kept = [p and ok for p, ok in zip(pair_proposed, yes, strict=True)]
    return {
        "requested": sum(both_requested),
        "other": n - sum(both_requested),
        "head": counts(yes),
        "before": counts(pair_proposed, exact),
        "after": counts(kept, exact),
    }
