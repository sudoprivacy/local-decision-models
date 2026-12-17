"""Validate frozen purpose readouts. This module can only abstain on existing advice."""
from home_power_speech_probe import flags_reported, margins


def reject_one_step(features, readouts):
    return flags_reported(margins(features, readouts))


def load_task_views(paths, digests):
    """Load the three pinned projections in purpose, last-token, mean-token order."""
    import numpy as np
    from pack_power_attribution import read_view

    if len(paths) != 3 or len(digests) != 3 or len(set(digests)) != 3:
        raise ValueError("Expected three distinct pinned task views")
    result = []
    for path, digest in zip(paths, digests, strict=True):
        center, weight = read_view(path, digest)
        for array in (center, weight):
            if array.shape != (4096,) or array.dtype != np.float64 or not np.isfinite(array).all():
                raise ValueError("Invalid task projection")
            array.setflags(write=False)
        if not np.any(weight):
            raise ValueError("Empty task projection")
        result.append((center, weight))
    return tuple(result)


def review_channel_advice(proposal, captured, readouts):
    """May abstain from one channel proposal, but never supplies a target or action."""
    if proposal["action"] not in ("close_contact", "open_contact") or not proposal.get("room_contact"):
        return proposal
    if (proposal.get("mode") != "advice" or proposal.get("executed") is not False
            or proposal.get("target") in (None, "group") or proposal.get("members")
            or len(captured) != 1 or captured[0].shape != (3, 4096)):
        raise ValueError("Expected one unexecuted proposal and a matching purpose feature")
    return _review(proposal, captured[0], readouts)


def review_contact_speech(proposal, captured, attribution):
    """Remove a surviving single or group contact action attributed to another person."""
    if proposal["action"] not in ("close_contact", "open_contact"):
        return proposal
    from home_power_veto import AttributedPower, reported_speech

    if (proposal.get("mode") != "advice" or proposal.get("executed") is not False
            or len(captured) != 1 or not isinstance(attribution, AttributedPower)):
        raise ValueError("Contact attribution requires unexecuted advice and a single frozen purpose pass")
    if reported_speech(captured[0], attribution):
        return _abstain(proposal)
    return proposal


def review_lamp_advice(proposal, captured, readouts):
    """Abstain when a uniform power change would omit another part of the request."""
    if proposal["action"] not in ("turn_on", "turn_off"):
        return proposal
    if (proposal.get("mode") != "advice" or proposal.get("executed") is not False
            or len(captured) != 1 or captured[0].shape != (3, 4096)):
        raise ValueError("Expected unexecuted power advice and one purpose feature")
    return _review(proposal, captured[0], readouts)


def _review(proposal, features, readouts):
    if not reject_one_step(features, readouts):
        return proposal
    return _abstain(proposal)


def _abstain(proposal):
    return {**{k: proposal[k] for k in ("mode", "model", "observed_at", "executed", "inference_ms")},
            "target": None, "action": "clarify"}
