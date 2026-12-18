"""Review the type and object of proposed power and backlight operations."""

from contextlib import contextmanager

from home_lamp_name_context import _single_reference, capture, review_single_feature


@contextmanager
def capture_lamp_object(raw, tokenizer, mentions):
    from home_jev_choice_readout import purpose_collector

    previous = purpose_collector.get()
    if previous is None or mentions:
        raise ValueError("Expected a fresh purpose observation")

    def collect(hidden, input_ids=None):
        previous(hidden, input_ids)
        if mentions or input_ids is None:
            raise ValueError("Inconsistent purpose features")
        _, offsets, unit = capture(raw, input_ids[0].detach().cpu().tolist(), hidden, tokenizer)
        mentions.append((raw, offsets, unit))

    token = purpose_collector.set(collect)
    try:
        yield
    finally:
        purpose_collector.reset(token)


def review_lamp_object(advice, raw, devices, mentions, projections, *, veto=None):
    """Only abstain. Do not substitute a target or generate a new operation."""
    if advice["action"] in ("turn_on", "turn_off"):
        return review_single_feature(advice, raw, devices, mentions, projections, joint=True, veto=veto)
    if advice["action"] not in ("backlight_on", "backlight_off"):
        return advice
    if advice.get("mode") != "advice" or advice.get("executed") is not False or advice.get("members"):
        raise ValueError("Expected a single backlight suggestion")
    # A complete lamp name cannot identify a panel. A separate panel mention
    # is evaluated by the normal member and property checks.
    if _single_reference(raw, devices) is None:
        return advice
    targets = [d for d in devices if d["label"] == advice.get("target") and d["product_type"] in (7, 13)]
    if len(targets) == 1:
        panel = targets[0]
        for name in {panel["label"], panel.get("display_name")}:
            if not name:
                continue
            start = raw.find(name)
            end = start + len(name)
            if start >= 0 and (end == len(raw) or not (name[-1].isdecimal() and raw[end].isdecimal())):
                return advice
    return {**{k: advice[k] for k in ("mode", "model", "observed_at", "executed", "inference_ms")},
            "target": None, "action": "clarify"}
