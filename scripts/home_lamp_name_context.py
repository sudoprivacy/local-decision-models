"""Read model states around a registered lamp name without changing the original turn."""

import json


def offsets(tokenizer, ids, raw):
    """Verified JSON offsets, including non-ASCII names and escaped quotes."""
    if not ids or not isinstance(raw, str) or not raw:
        raise ValueError("Missing raw turn")
    text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    serialized = json.dumps({"员工原话": raw}, ensure_ascii=False)
    if text.count(serialized) != 1:
        raise ValueError("Expected one employee utterance")
    start = text.index(serialized) + len('{"员工原话": "')
    end = text.index(serialized) + len(serialized) - 2
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    bounds = encoded["offset_mapping"]
    if encoded["input_ids"] != ids or len(bounds) != len(ids):
        raise ValueError("Retokenization mismatch")
    indices = [i for i, (left, right) in enumerate(bounds) if left < end and right > start]
    if not indices or bounds[indices[0]][0] > start or bounds[indices[-1]][1] < end:
        raise ValueError("Incomplete utterance")
    first, stop = indices[0], indices[-1] + 1
    return first, stop, [(a - start, b - start) for a, b in bounds[first:stop]]


def _json_len(s):
    return len(json.dumps(s, ensure_ascii=False)) - 2


def name_bounds(raw, name, ranges):
    if not isinstance(name, str) or not name.strip() or raw.count(name) != 1:
        return None
    pos = raw.index(name)
    start, end = _json_len(raw[:pos]), _json_len(raw[:pos + len(name)])
    match = [i for i, (a, b) in enumerate(ranges) if a < end and b > start]
    if not match or ranges[match[0]][0] > start or ranges[match[-1]][1] < end:
        raise ValueError("Incomplete name offsets")
    return match[0], match[-1] + 1


def context(raw, name, ranges, unit_tokens):
    """Three views of a single mention. No action, command or target classification here."""
    import numpy as np

    if (unit_tokens.ndim != 2 or len(unit_tokens) != len(ranges) or not len(unit_tokens)
            or not np.isfinite(unit_tokens).all()):
        raise ValueError("Invalid utterance states")
    bounds = name_bounds(raw, name, ranges)
    if bounds is None:
        return None
    left, right = bounds
    outside = np.concatenate((unit_tokens[:left], unit_tokens[right:]), axis=0)
    if len(outside) == 0:
        return None
    # End-of-mention is a structural boundary. Include the prefix if there is no suffix.
    suffix = unit_tokens[right:]
    return np.stack((outside.mean(axis=0),
                     (suffix if len(suffix) else outside).mean(axis=0),
                     suffix[0] if len(suffix) else outside[-1]))


def capture(text, ids, hidden, tokenizer):
    """Derive the regular purpose views and keep the raw-turn token states for this turn only."""
    import torch
    from home_utterance_pool import pool

    if hidden.ndim != 3 or hidden.shape[0] != 1 or len(ids) != hidden.shape[1]:
        raise ValueError("Inconsistent model inputs")
    start, stop, ranges = offsets(tokenizer, ids, text)
    unit = torch.nn.functional.normalize(hidden[0, start:stop].float(), dim=-1)
    return pool(hidden, (start, stop))[:3], ranges, unit.detach().cpu().numpy().copy()


def _single_reference(raw, devices):
    """Find an unambiguous full name in the current lamp inventory, independent of any model choice."""
    if not isinstance(raw, str) or not raw:
        return None
    mentions = set()
    for row in devices:
        if row["product_type"] != 3:
            continue
        refs = {row["label"], row.get("display_name")}
        if row.get("demo_lamp") is True:
            refs.add("办公室演示灯")
        for name in refs:
            if not name:
                continue
            start = raw.find(name)
            while start >= 0:
                mentions.add((start, start + len(name), row["label"]))
                start = raw.find(name, start + 1)
    # Retain maximal spans. Identical aliases on distinct devices remain ambiguous.
    maximal = [m for m in mentions if not any(
        a <= m[0] and b >= m[1] and (a, b) != m[:2] for a, b, _ in mentions
    )]
    if len(maximal) != 1:
        return None
    left, right, label = maximal[0]
    if right < len(raw) and raw[right - 1].isdecimal() and raw[right].isdecimal():
        return None
    return label, raw[left:right]


def selected_name(raw, target, devices):
    """Locate a unique registered mention; never infer identity from substrings of a longer name."""
    if not target:
        return None
    match = _single_reference(raw, devices)
    return match[1] if match and match[0] == target else None


def review_brightness_target(advice, raw, devices):
    """Abstain if the only explicitly named lamp conflicts with the 9B brightness target.

    No alternative target or command is inferred. Lack of an exact mention is not
    itself evidence of a mismatch. Multiple mentions need a separate scope review.
    """
    if advice["action"] not in ("brighten", "dim") or "room_brightness" not in advice:
        return advice
    if (advice.get("mode") != "advice" or advice.get("executed") is not False
            or not isinstance(raw, str) or not raw.strip() or advice.get("members")
            or sum(row["label"] == advice.get("target") and row["product_type"] == 3 for row in devices) != 1):
        raise ValueError("Expected a single unexecuted lamp brightness proposal")
    match = _single_reference(raw, devices)
    if match is None or match[0] == advice["target"]:
        return advice
    return {**{k: advice[k] for k in ("mode", "model", "observed_at", "executed", "inference_ms")},
            "action": "clarify", "target": None}


def review_single_feature(advice, raw, devices, mentions, readouts, *, joint=False, veto=None):
    """A model decision can only abstain on a surviving, explicitly named lamp power proposal."""
    if advice["action"] not in ("turn_on", "turn_off") or not advice.get("target"):
        return advice
    target = advice["target"]
    members = advice.get("members")
    if target == "group":
        # A group containing just the named lamp must pass the same object check.
        # Never change the selected target, action, group or membership.
        if not joint or veto is None or not isinstance(members, list) or len(members) != 1:
            return advice
        target = members[0]
    elif members:
        return advice
    if advice.get("mode") != "advice" or advice.get("executed") is not False:
        raise ValueError("Expected unexecuted power advice")
    name = selected_name(raw, target, devices)
    if not name:
        return advice
    if len(mentions) != 1:
        raise ValueError("Expected one matching purpose capture")
    observed, ranges, tokens = mentions[0]
    if observed != raw:
        raise ValueError("Incorrect raw turn")
    views = context(raw, name, ranges, tokens)
    if views is None:
        return advice
    if joint:
        from home_lamp_object_contrasts import functional
        from home_power_speech_probe import margins

        if not functional(margins(views, readouts)) and (veto is None or not functional(margins(views, veto))):
            return advice
        return {**{k: advice[k] for k in ("mode", "model", "observed_at", "executed", "inference_ms")},
                "action": "clarify", "target": None}
    from home_action_completeness import review_lamp_advice

    return review_lamp_advice(advice, [views], readouts)


def recheck_context(raw, devices, inputs, options, purpose, action):
    """Include the gateway name only for a second vote on this exact, online lamp."""
    if (purpose != "operate" or action != "unsupported" or inputs.get("用户原话") != raw
            or not {"turn_off", "turn_on", "unsupported"} <= set(options)):
        return None
    target = inputs.get("选中的设备")
    if not target:
        return None
    row = inputs.get("设备", {}).get(target)
    if not row or row.get("在线") is not True or row.get("power") is not True:
        return None
    alias = row.get("网关名称")
    if not alias or alias == target or selected_name(raw, target, devices) != alias:
        return None
    matches = [d for d in devices if d["label"] == target]
    if (len(matches) != 1 or matches[0].get("display_name") != alias or matches[0].get("online") is not True
            or matches[0].get("state", {}).get("power") is not True):
        return None
    return {**inputs, "选中的设备": f"{alias}（{target}）"}
