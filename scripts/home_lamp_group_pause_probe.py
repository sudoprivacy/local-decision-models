"""Offline experiment on withdrawals of a proposed power change to several lamps."""

from home_power_veto import AttributedPower, _majority


def review_group(advice, captured, readout, devices):
    """Only abstain on one valid, unexecuted group power proposal. Never select members."""
    if advice.get("target") != "group" or advice["action"] not in ("turn_on", "turn_off"):
        return advice
    if advice.get("mode") != "advice" or advice.get("executed") is not False:
        raise ValueError("Expected unexecuted group advice")
    lamps = {d["label"] for d in devices if d["product_type"] == 3}
    members = advice.get("members")
    if (not isinstance(members, list) or len(members) < 2
            or not all(isinstance(key, str) and key in lamps for key in members)
            or len(set(members)) != len(members)):
        raise ValueError("Expected distinct registered lamps")
    if not isinstance(readout, AttributedPower) or readout.pause is None or len(captured) != 1:
        raise ValueError("Expected one aligned resolved purpose capture")
    if not _majority(captured[0], *readout.pause):
        return advice
    return {**{k: advice[k] for k in ("mode", "model", "observed_at", "executed", "inference_ms")},
            "target": None, "action": "clarify"}
