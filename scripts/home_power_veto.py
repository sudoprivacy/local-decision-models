"""Optional power-only abstention from the frozen purpose pass. No device transport."""
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
from pathlib import Path


def load_veto(path, expected):
    import numpy as np

    payload = Path(path).read_bytes()
    if sha256(payload).hexdigest() != expected:
        raise ValueError("Frozen purpose projection mismatch")
    with np.load(BytesIO(payload), allow_pickle=False) as data:
        if sorted(data.files) != ["center", "weights"]:
            raise ValueError("Expected a centered four-class projection")
        center, weights = data["center"], data["weights"]
    for a, shape in ((center, (4096,)), (weights, (4096, 4))):
        if a.shape != shape or a.dtype != np.float64 or not np.isfinite(a).all():
            raise ValueError("Invalid frozen purpose projection")
        a.setflags(write=False)
    return center, weights


@contextmanager
def capture_one(buff, raw=None, tokenizer=None):
    from home_jev_choice_readout import purpose_collector

    if buff or purpose_collector.get() is not None:
        raise ValueError("Purpose capture must be unique to one request")
    def collect(hidden, input_ids=None):
        if buff or hidden.ndim != 3 or hidden.shape[0] != 1 or hidden.shape[-1] != 4096:
            raise ValueError("Unexpected purpose feature batch")
        if tokenizer is not None:
            from home_utterance_pool import pool, span

            if input_ids is None or input_ids.shape != hidden.shape[:2]:
                raise ValueError("Missing aligned purpose inputs")
            bounds = span(tokenizer, input_ids[0].detach().cpu().tolist(), raw)
            buff.append(pool(hidden, bounds)[:3])
            return
        buff.append(hidden[:, -1, :].detach().float().cpu().numpy().copy())
    token = purpose_collector.set(collect)
    try:
        yield
    finally:
        purpose_collector.reset(token)


def unanimous_on(captured, readout, utterance_readouts):
    """Corroborate an already-on observation. This never supplies a power action."""
    return agrees_on_power(captured, readout, utterance_readouts, "turn_on")


def agrees_on_power(captured, readout, utterance_readouts, action):
    """Require three same-request views of a separately proposed direction."""
    from home_power_purpose_probe import classify

    if action not in ("turn_on", "turn_off"):
        return False
    if len(captured) != 1 or readout is None or not utterance_readouts or len(utterance_readouts) != 2:
        return False
    if captured[0].shape != (3, 4096):
        return False
    expected = "on" if action == "turn_on" else "off"
    return all(classify([row], projection)[0][0] == expected
               for row, projection in zip(captured[0], (readout, *utterance_readouts), strict=True))


def review_power(advice, captured, readout, utterance_readouts=None):
    """Reject a conflicting power operation; never add a member or change direction."""
    if advice["action"] not in ("turn_on", "turn_off"):
        return advice
    if len(captured) != 1:
        raise ValueError("No unique purpose feature for this lamp suggestion")
    from home_power_purpose_probe import classify

    projections = [readout]
    if utterance_readouts is not None:
        if len(utterance_readouts) != 2:
            raise ValueError("Expected two independent utterance views")
        projections.extend(utterance_readouts)
    votes = [classify([v], head)[0] for v, head in zip(captured[0], projections, strict=True)]
    margins = sorted((gap for vote, gap in votes if vote == "hold"), reverse=True)
    quorum = len(projections) // 2 + 1
    # An exclusion can cause the group direction scorer to invert the request.
    # If the full purpose pass and an utterance view agree on the opposite
    # direction, abstain; these scores may neither rewrite nor authorize a plan.
    opposite = "on" if advice["action"] == "turn_off" else "off"
    conflict = (advice.get("target") == "group" and utterance_readouts is not None
                and votes[0][0] == opposite and any(v == opposite for v, _ in votes[1:]))
    if len(margins) < quorum and not conflict:
        return advice
    margin = margins[quorum - 1] if len(margins) >= quorum else 0
    # A conflicting vote cannot be used as a positive command, even with a small margin.
    return {"mode": advice["mode"], "model": advice["model"], "observed_at": advice["observed_at"],
            "executed": False, "target": None, "action": "hold" if margin >= 0.1 else "clarify",
            "inference_ms": advice["inference_ms"]}
