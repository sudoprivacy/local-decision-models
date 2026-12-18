"""Shadow review of unresolved lamp groups. No event handling or device access."""

import re

from home_family_proposal_trial import _key, series_for_proposal
from home_group_contrasts import questions, verdict


def bound_series(raw, groups):
    """Require one intact inventory series and no individually addressed lamp."""
    lamps = groups.get("全部灯具", [])
    if not (3 <= len(lamps) <= 13):
        return None
    labels = {row["label"]: row for row in lamps}
    if len(labels) != len(lamps):
        return None
    inventory = [row.get("display_name", row["label"]) for row in lamps]
    # Display names can differ from registered device labels.
    if not raw.strip() or any(_key(label) in _key(raw) for label in labels):
        return None
    matches = []
    for key, rows in groups.items():
        if not key.startswith("全部") or not 2 <= len(rows) < len(lamps):
            continue
        if any(labels.get(row["label"]) != row or row.get("product_type") != 3
               or row.get("online") is not True for row in rows):
            continue
        chosen = [row.get("display_name", row["label"]) for row in rows]
        family = series_for_proposal(raw, inventory, chosen)
        if family and key == "全部" + family:
            matches.append((key, family, inventory, chosen))
    return matches[0] if len(matches) == 1 else None


def review_series(raw, groups, original, *, device_class, prior_direction, specialist, general, score):
    """Re-score a disputed group only. The caller still applies the ordinary downstream checks."""
    if (original.get("action") != "clarify" or original.get("target") != "clarify"
            or original.get("members") or original.get("reason") or device_class != "lamp"
            or specialist not in ("only/on", "only/off") or general != specialist):
        return original
    action = "turn_" + specialist.split("/")[1]
    if prior_direction not in (action, "unclear"):
        return original
    match = bound_series(raw, groups)
    if not match:
        return original
    key, family, inventory, selected = match
    # Keep the employee utterance unchanged in all four ballots. A different
    # rendering is extra context for the scope pair, never a replacement command.
    fields = {"员工原话": raw, "灯具类别": family, "把这个类别称为甲类后的原话": raw.replace(family, "甲类设备")}
    question = "是否只操作甲类设备，其他设备都维持不变？"
    options = {"yes": "只动甲类设备", "no": "并非只动甲类设备"}
    ballots = ((fields, question, options), (fields, question, dict(reversed(list(options.items())))),
               *questions(raw, inventory, selected, action))
    votes, cost = score(ballots)
    first, second, left, right = votes
    measured = {**original, "inference_ms": original["inference_ms"] + cost}
    if (first, second) != ("yes", "yes") or verdict((left, right)) != "agree":
        return measured
    return {**measured, "target": "group", "action": action, "group": key,
            "members": [row["label"] for row in groups[key]]}


def incomplete_series(raw, groups, selected):
    """Check both partial selection of a series and expansion of a named member.

    Only compare catalog identities. A conflict can withdraw a proposal, never
    select an action, add a device or silently narrow a requested operation.
    """
    from home_group_scope_audit import referenced_series

    lamps = groups.get("全部灯具", [])
    keys = [_key(row.get("display_name", row["label"])) for row in lamps]
    labels = [_key(row["label"]) for row in lamps]
    text = _key(raw)
    named = {i for i, (key, label) in enumerate(zip(keys, labels, strict=True))
             if any(re.search(re.escape(alias) + r"(?![0-9])", text) for alias in (key, label))}
    # A registered label may be used instead of the display name. Resolve
    # aliases back to the same inventory indices before comparing siblings.
    found = referenced_series(raw, keys, named_indices=named)
    for indices in found.values():
        subset = {lamps[i]["label"] for i in indices}
        addressed = {lamps[i]["label"] for i in indices.intersection(named)}
        chosen = subset.intersection(selected)
        if addressed:
            if chosen.intersection(addressed) and chosen.difference(addressed):
                return True
            continue
        if 0 < len(chosen) < len(subset):
            return True
    return False


def check_group_object(raw, groups, proposal, *, proposed_after_clarification, classify):
    """Apply the same feature check to original and newly proposed groups.

    classify receives a catalog name. It must use the matching raw-turn model
    features and return True for a function, False for power or None to abstain.
    """
    if (proposal.get("target") != "group" or proposal.get("action") not in ("turn_on", "turn_off")):
        return proposal
    stop = {"target": "clarify", "action": "clarify", "inference_ms": proposal["inference_ms"]}
    selected = proposal.get("members") or []
    all_lamps = {r["label"] for r in groups.get("全部灯具", ())}
    if (not isinstance(selected, list) or len(selected) < 2 or len(set(selected)) != len(selected)
            or not set(selected).issubset(all_lamps)):
        return stop
    if incomplete_series(raw, groups, selected):
        return stop
    match = bound_series(raw, groups)
    if match is None:
        return stop if proposed_after_clarification else proposal
    key, name, _, _ = match
    if proposed_after_clarification and set(selected) != {r["label"] for r in groups[key]}:
        return stop
    feature = classify(name)
    if feature is False:
        return proposal
    if feature is True or proposed_after_clarification:
        return stop
    if feature is not None:
        raise ValueError("Unexpected feature vote")
    return proposal


def review_lamp_group(raw, groups, original, *, classify, prior_direction=None, specialist=None, general=None,
                      score=None):
    """Offline review after the selector identifies lamps, before the usual final checks.

    Reuse a complete prior proposal where possible. Never let a second pass
    issue a group proposal without checking the object of the request.
    """
    proposed_after_clarification = original.get("action") == "clarify"
    proposal = original
    if proposed_after_clarification and score is not None:
        proposal = review_series(raw, groups, original, device_class="lamp", prior_direction=prior_direction,
                                 specialist=specialist, general=general, score=score)
    return check_group_object(raw, groups, proposal, proposed_after_clarification=proposed_after_clarification,
                              classify=classify)
