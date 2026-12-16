"""Compare uniform group proposals against independently reviewed complete requests.

This offline audit deliberately distinguishes withdrawing an incorrect proposal
from solving a mixed request. The old service response is never a gold label.
"""
from collections import Counter


def compare_group(frame, reply):
    """Measure just the uniform power path. No action or gateway integration."""
    if not isinstance(frame, dict) or not isinstance(reply, dict):
        raise ValueError("Expected a sealed case and an advice object")
    if (reply.get("executed") is not False or reply.get("mode") != "advice"
            or not frame.get("observed_at") or reply.get("observed_at") != frame["observed_at"]):
        raise ValueError("Advice must be unexecuted and bound to this observation")
    expected = frame["power_goals"]
    extra = frame["other_required"]
    if (not isinstance(expected, dict) or type(extra) is not bool
            or any(not isinstance(n, str) or not n.strip() or type(p) is not bool for n, p in expected.items())):
        raise ValueError("Invalid independently reviewed power targets")
    if not extra and (len(expected) < 2 or len(set(expected.values())) != 1):
        raise ValueError("Expected a uniform group or an explicit additional requirement")
    if reply["action"] == "clarify" and reply["target"] == "clarify" and not reply.get("members"):
        return "unresolved"
    if reply["target"] != "group" or reply["action"] not in ("turn_on", "turn_off"):
        return "other_path"
    members = reply.get("members")
    if (not isinstance(members, list) or len(members) < 2
            or not all(isinstance(s, str) and s.strip() for s in members) or len(set(members)) != len(members)):
        raise ValueError("Incomplete or duplicated proposal")
    proposed = dict.fromkeys(members, reply["action"] == "turn_on")
    if extra:
        return "incomplete_or_wrong"
    return "exact" if proposed == expected else "wrong"


def transitions(cases, before, after):
    """Each dictionary must be keyed by the same sealed request identifiers."""
    if not cases or cases.keys() != before.keys() or cases.keys() != after.keys():
        raise ValueError("Missing or unexpected case")
    return Counter((compare_group(row, before[k]), compare_group(row, after[k])) for k, row in cases.items())
