"""Review the type and object of proposed power and backlight operations."""

from contextlib import contextmanager

from home_lamp_name_context import _single_reference, capture, review_single_feature, selected_name


def task_for_named_lamp(advice, raw, room, original, named):
    """Choose a completeness classifier for an existing proposal without selecting any device."""
    if (named is None or advice.get("action") not in ("turn_on", "turn_off")
            or advice.get("mode") != "advice" or advice.get("executed") is not False
            or advice.get("members") or advice.get("target") in (None, "group")
            or not room.get("observed_at") or advice.get("observed_at") != room["observed_at"]):
        return original
    devices = room["devices"]
    target = advice["target"]
    if not selected_name(raw, target, devices):
        return original
    matching = [d for d in devices if d["label"] == target]
    if len(matching) != 1 or matching[0].get("online") is not True:
        return original
    if matching[0].get("state", {}).get("power") is not (advice["action"] == "turn_off"):
        return original
    return named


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


def review_lamp_object(advice, raw, devices, mentions, projections):
    """Only abstain. Do not substitute a target or generate a new operation."""
    if advice["action"] in ("turn_on", "turn_off"):
        return review_single_feature(advice, raw, devices, mentions, projections, joint=True)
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
