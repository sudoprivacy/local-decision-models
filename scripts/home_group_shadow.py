"""Shadow review of unresolved lamp groups. No event handling or device access."""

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
