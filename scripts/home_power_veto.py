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
def capture_one(buff):
    from home_jev_choice_readout import purpose_collector

    if buff or purpose_collector.get() is not None:
        raise ValueError("Purpose capture must be unique to one request")
    def collect(hidden):
        if buff or hidden.ndim != 3 or hidden.shape[0] != 1 or hidden.shape[-1] != 4096:
            raise ValueError("Unexpected purpose feature batch")
        buff.append(hidden[:, -1, :].detach().float().cpu().numpy().copy())
    token = purpose_collector.set(collect)
    try:
        yield
    finally:
        purpose_collector.reset(token)


def review_power(advice, captured, readout):
    """Reject a conflicting power operation; never add a member or change direction."""
    if advice["action"] not in ("turn_on", "turn_off"):
        return advice
    if len(captured) != 1:
        raise ValueError("No unique purpose feature for this lamp suggestion")
    from home_power_purpose_probe import classify

    ((vote, margin),) = classify(captured[0], readout)
    if vote != "hold":
        return advice
    # A conflicting vote cannot be used as a positive command, even with a small margin.
    return {"mode": advice["mode"], "model": advice["model"], "observed_at": advice["observed_at"],
            "executed": False, "target": None, "action": "hold" if margin >= 0.1 else "clarify",
            "inference_ms": advice["inference_ms"]}
