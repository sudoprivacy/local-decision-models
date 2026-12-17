"""Check whether an existing lamp proposal agrees with the frozen reference readout."""

import re

from home_family_review_cases import normalized
from home_lamp_reference_review import FIELD, FIELDS, KINDS


def _same_series(name, inventory):
    """A terminal inventory number does not establish any physical location."""
    def series(item):
        return re.sub(r"[-_]*[0-9]+$", "", item)

    prefix = series(name)
    return bool(prefix and prefix != name and sum(series(item) == prefix for item in inventory) > 1)


def _visible(text, alias):
    if not alias:
        return False
    end = r"(?![0-9])" if alias[-1].isdigit() else ""
    return bool(re.search(re.escape(alias) + end, text))


def review_reference(raw, room, proposal, votes):
    """Post-score review only. No action or target can be created or redirected."""
    action = proposal["action"]
    field = FIELD.get(action)
    if not field:
        return proposal
    if (proposal.get("mode") != "advice" or proposal.get("executed") is not False
            or not room.get("observed_at") or proposal.get("observed_at") != room["observed_at"]):
        raise ValueError("Expected unexecuted advice for the same observation")
    lamps = [row for row in room["devices"] if row["product_type"] == 3]
    labels = {row["label"]: normalized(row.get("display_name", row["label"])) for row in lamps}
    if not labels or len(labels) != len(lamps) or not all(labels.values()):
        raise ValueError("Expected a unique label for each lamp")
    group = proposal.get("target") == "group"
    selected = proposal.get("members") if group else [proposal.get("target")]
    if (not selected or any(label not in labels for label in selected) or len(set(selected)) != len(selected)
            or (group and len(selected) < 2) or (not group and proposal.get("members"))):
        raise ValueError("Inconsistent lamp proposal membership")
    kind, requested, joint = votes
    if (kind not in (*KINDS, "hold", None) or requested not in (*FIELDS, "hold", None)
            or joint not in ({k + "/" + f for k in KINDS for f in FIELDS} | {"hold/hold", None})):
        raise ValueError("Unexpected frozen reference classes")

    def decline():
        return {**{k: proposal[k] for k in ("mode", "model", "observed_at", "executed", "inference_ms")},
                "target": None, "action": "clarify"}

    if requested and requested != field and joint and joint.endswith("/" + requested):
        return decline()
    if group:
        return proposal
    name = labels[selected[0]]
    if kind == "many" and joint and joint.startswith("many/"):
        return decline()
    text = normalized(raw)
    matches = {label for label, alias in labels.items() if _visible(text, alias)}
    if kind == "place" and joint and joint.startswith("place/"):
        if selected[0] not in matches or list(labels.values()).count(name) != 1:
            return decline()
    if _same_series(name, labels.values()):
        # A display name containing a number, or a registered demo role, can
        # identify a unique sibling. A shared family stem alone cannot do so.
        if len(matches) == 1 and selected[0] not in matches:
            return decline()
        aliases = {name, normalized(selected[0])}
        if any(row["label"] == selected[0] and row.get("demo_lamp") is True for row in lamps):
            aliases.add("演示灯")
        if kind != "index" and not any(_visible(text, alias) for alias in aliases):
            return decline()
    return proposal
