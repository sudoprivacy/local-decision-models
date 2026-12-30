"""Offline counterfactual: does changing a contact's registered name change its role?

The original three questions are retained verbatim. The fourth perspective is
scored in the same batch. No alias is used to discover or address a device.
"""

from copy import deepcopy

import home_base_turn as turn
from home_base_score import score_batch

from ldm import home_base as h


def questions(room, text):
    """Restrict the comparison to one unambiguous occurrence of a panel or relay."""
    original = turn.questions(room, text)
    mentions = h._reference_spans(room.devices, text)
    if len(mentions) != 1 or len(original) != 3:
        raise ValueError("expected_one_contact_name")
    start, end, device = mentions[0]
    if device.kind not in ("panel", "relay"):
        raise ValueError("expected_contact_device")
    alias = h.KINDS[device.kind] + "甲"
    if alias in text or any(alias == other.name for other in room.devices) or alias == room.name:
        raise ValueError("ambiguous_contact_alias")
    replaced = text[:start] + alias + text[end:]
    h._text(replaced, 300)
    if replaced.count(alias) != 1:
        raise ValueError("ambiguous_contact_alias")
    alternate = deepcopy(original[1])
    state = alternate["state"]
    if state["指定对象"] != device.name or state["点名对象"] != {device.name: h.KINDS[device.kind]}:
        raise ValueError("inconsistent_contact_role")
    state.update(指定对象=alias, 点名对象={alias: h.KINDS[device.kind]}, 用户原话=replaced)
    return [original[0], original[1], alternate, original[-1]]


def compare(room, text, trace):
    """Validate the entire four-row score before reporting any alternative.

    The projected choices are for error analysis only. They are not a receipt
    for the original three-row request or permission to change its outcome.
    """
    batch = questions(room, text)
    if type(trace) is not dict or type(trace.get("votes")) is not list or len(trace["votes"]) != 4:
        raise ValueError("expected_contact_scores")
    scores = [p for _, p in trace["votes"]]
    rebuilt = score_batch(batch, lambda _: (scores, trace["ms"]), turn_review=True)
    if rebuilt != trace:
        raise ValueError("unbound_contact_scores")
    route, original, alternate, scope = [v for v, _ in rebuilt["votes"]]
    return (
        turn.resolve(room, text, [route, original, scope]),
        turn.resolve(room, text, [route, alternate, scope]),
    )
