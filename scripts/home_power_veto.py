"""Optional power-only abstention from the frozen purpose pass. No device transport."""
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import NamedTuple


class AttributedPower(NamedTuple):
    base: tuple
    centers: object
    weights: object
    pause: tuple | None = None


def load_veto(path, expected, *, allow_attribution=False):
    import numpy as np

    payload = Path(path).read_bytes()
    if sha256(payload).hexdigest() != expected:
        raise ValueError("Frozen purpose projection mismatch")
    with np.load(BytesIO(payload), allow_pickle=False) as data:
        fields = sorted(data.files)
        speech_fields = ["center", "speech_centers", "speech_weights", "weights"]
        interrupted = fields == sorted([*speech_fields, "pause_centers", "pause_weights"])
        attributed = allow_attribution and (fields == speech_fields or interrupted)
        if not attributed and fields != ["center", "weights"]:
            raise ValueError("Expected a centered four-class projection")
        center, weights = data["center"], data["weights"]
        if attributed:
            speech = data["speech_centers"], data["speech_weights"]
        pause = (data["pause_centers"], data["pause_weights"]) if interrupted else None
    arrays = [(center, (4096,)), (weights, (4096, 4))]
    if attributed:
        arrays.extend((view, (3, 4096)) for view in speech)
    if pause is not None:
        arrays.extend((view, (3, 4096)) for view in pause)
    for a, shape in arrays:
        if a.shape != shape or a.dtype != np.float64 or not np.isfinite(a).all():
            raise ValueError("Invalid frozen purpose projection")
        a.setflags(write=False)
    if attributed:
        if not np.any(speech[1] != 0, axis=1).all():
            raise ValueError("Empty speech projection")
        if pause is not None and not np.any(pause[1] != 0, axis=1).all():
            raise ValueError("Empty pause projection")
        return AttributedPower((center, weights), *speech, pause)
    return center, weights


def reported_speech(features, readout):
    """Only veto a proposed power action. Never infer direction, membership or consent."""
    return _majority(features, readout.centers, readout.weights)


def _majority(features, centers, weights):
    import numpy as np
    from home_power_purpose_probe import normalized

    if features.shape != (3, 4096):
        raise ValueError("Speech attribution requires all three purpose views")
    rows = normalized(features, centers)
    votes = (rows * weights).sum(axis=1)
    if not np.isfinite(votes).all():
        raise ValueError("Invalid speech projection")
    return np.count_nonzero(votes > 0) >= 2


def review_single_pause(advice, captured, readout, devices):
    """Apply a withdrawal veto only to a surviving proposal for one known lamp."""
    if (not isinstance(readout, AttributedPower) or readout.pause is None
            or advice["action"] not in ("turn_on", "turn_off")
            or advice.get("target") in (None, "group") or advice.get("members")):
        return advice
    if not any(d["product_type"] == 3 and d["label"] == advice["target"] for d in devices):
        return advice
    if advice.get("mode") != "advice" or advice.get("executed") is not False or len(captured) != 1:
        raise ValueError("Expected unexecuted single-lamp advice and one purpose feature")
    if not _majority(captured[0], *readout.pause):
        return advice
    return {**{k: advice[k] for k in ("mode", "model", "observed_at", "executed", "inference_ms")},
            "target": None, "action": "clarify"}


@contextmanager
def capture_one(buff, raw=None, tokenizer=None, *, mentions=None):
    from home_jev_choice_readout import purpose_collector

    if mentions is not None and (mentions or tokenizer is None or not raw):
        raise ValueError("Expected fresh lamp context and original tokenization")
    if buff or purpose_collector.get() is not None:
        raise ValueError("Purpose capture must be unique to one request")
    def collect(hidden, input_ids=None):
        if buff or hidden.ndim != 3 or hidden.shape[0] != 1 or hidden.shape[-1] != 4096:
            raise ValueError("Unexpected purpose feature batch")
        if tokenizer is not None:
            from home_utterance_pool import pool, span

            if input_ids is None or input_ids.shape != hidden.shape[:2]:
                raise ValueError("Missing aligned purpose inputs")
            ids = input_ids[0].detach().cpu().tolist()
            if mentions is not None:
                from home_lamp_name_context import capture

                features, ranges, tokens = capture(raw, ids, hidden, tokenizer)
                buff.append(features)
                mentions.append((raw, ranges, tokens))
                return
            bounds = span(tokenizer, ids, raw)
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
    from home_power_purpose_probe import classify

    if len(captured) != 1 or readout is None or not utterance_readouts or len(utterance_readouts) != 2:
        return False
    if captured[0].shape != (3, 4096):
        return False
    if isinstance(readout, AttributedPower):
        # Only the final review can abstain. Keep all candidate generation unchanged.
        readout = readout.base
    return all(classify([row], projection)[0][0] == "on"
               for row, projection in zip(captured[0], (readout, *utterance_readouts), strict=True))


def review_power(advice, captured, readout, utterance_readouts=None):
    """Reject a conflicting power operation; never add a member or change direction."""
    if advice["action"] not in ("turn_on", "turn_off"):
        return advice
    if len(captured) != 1:
        raise ValueError("No unique purpose feature for this lamp suggestion")
    from home_power_purpose_probe import classify

    reported = isinstance(readout, AttributedPower) and reported_speech(captured[0], readout)
    projections = [readout.base if isinstance(readout, AttributedPower) else readout]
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
    if len(margins) < quorum and not conflict and not reported:
        return advice
    margin = margins[quorum - 1] if len(margins) >= quorum else 0
    # A conflicting vote cannot be used as a positive command, even with a small margin.
    return {"mode": advice["mode"], "model": advice["model"], "observed_at": advice["observed_at"],
            "executed": False, "target": None, "action": "hold" if margin >= 0.1 else "clarify",
            "inference_ms": advice["inference_ms"]}
