"""Independent direction check for one contact mentioned alongside another device.

Offline planners only. Check the original channel against the catalog, and
withhold the whole request if either effect model disagrees. The optional
typed view changes one question, never the addressing or review text.
"""

from copy import deepcopy

import home_base_room_service as service
from home_base_prepare import encoded, sha

from ldm import home_base as home
from ldm.home_base_scope import target_conflict
from ldm.home_base_yeelight import from_snapshot

VERSION = "home.mixed.contact.v1"


def _single_endpoint(room, text):
    named = home._references(room, text)
    endpoints = [item for item in named if item.kind in ("panel", "relay")]
    return endpoints[0] if len(named) == 2 and len(endpoints) == 1 else None


def typed_role(room, text, rows):
    """Use the product type for one role only. Leave all other 9B questions intact."""
    target = _single_endpoint(room, text)
    if not target or len(rows) != 4:
        return rows
    spans = [(a, b) for a, b, d in home._reference_spans(room.devices, text) if d == target]
    alias = home.KINDS[target.kind] + "甲"
    if len(spans) != 1 or alias in text or alias == room.name or any(alias == d.name for d in room.devices):
        return rows
    a, b = spans[0]
    masked = text[:a] + alias + text[b:]
    if masked.count(alias) != 1 or len(masked) > 300:
        return rows
    questions = home.questions(room, text)
    (ix,) = [i for i, q in enumerate(questions) if q["state"].get("指定对象") == target.name]
    expected = questions[ix]
    state, question = rows[ix]
    if state != expected["state"] or question != expected["question"]:
        raise ValueError("different_endpoint_question")
    updated = deepcopy(rows)
    item = updated[ix][0]
    item["指定对象"] = alias
    item["点名对象"] = {alias if k == target.name else k: v for k, v in state["点名对象"].items()}
    item["用户原话"] = masked
    return updated


def needs_review(plan, room, text, registered):
    """The other object can be a write or a preserve. Never mix two contacts."""
    service._advice(plan)
    if plan["route"] != "write":
        return False
    ops = [step for step in plan["steps"] if step["operation"] in ("close", "open")]
    if not ops:
        return False
    named = home._references(room, text)
    endpoints = [item for item in named if item.kind in ("panel", "relay")]
    if len(endpoints) == 2:
        return False  # separate two-channel reviewer
    goals = {step["device"] for step in plan["steps"]} | set(plan["preserve"])
    if len(ops) != 1 or len(endpoints) != 1 or goals != {item.name for item in named}:
        raise ValueError("inconsistent_contact_targets")
    step = ops[0]
    direction = step["operation"]
    decision = home.Decision("write", ((step["device"], f"{direction}:{step['channel']}"),))
    if target_conflict(room, text, decision, tuple(registered)):
        raise ValueError("unverified_contact_address")
    return len(named) > 1


def confirm(plan, room, text, registered, vote):
    if not needs_review(plan, room, text, registered):
        return plan, ()
    (direction,) = [s["operation"] for s in plan["steps"] if s["operation"] in ("open", "close")]
    findings = vote(room, text)
    if (
        type(findings) is not tuple
        or len(findings) != 2
        or any(v not in ("open", "close", "withhold", "other") for v in findings)
    ):
        raise ValueError("missing_contact_opinions")
    if findings == (direction, direction):
        return plan, findings
    return dict(plan, route="stop", steps=[], preserve=[], abstained="mixed_contact_direction"), findings


def load_votes(root, parent):
    """Use the two frozen reviewers from a verified room kit. No new fitting."""
    import json

    import home_base_room_kit as kit

    kit._layout(root, sealed=True)
    raw = (root / "room.json").read_bytes()
    if sha(raw) != parent:
        raise ValueError("different_room_kit")
    entries = json.loads(raw, object_pairs_hook=service.wire._unique)["effects"]
    checks = tuple(
        kit.effects.Checkpoint(root / name, entry["digest"], entry["design"], tuple(entry["chars"]))
        for name, entry in zip(kit._MEMBERS, entries, strict=True)
    )
    kit.effects.build(checks)  # verify the models are individually sealed and independent
    models = tuple(kit.effects._restore(item) for item in checks)

    def vote(room, text):
        row = kit.effects.guard.spans.encode(room, text)
        return tuple(model.predict([row])[0] for model in models)

    return vote


def capability_role(room, text, rows):
    """Present the channel evidence to the model without selecting an action.

    Preserve repeated and invalid selectors. The address checker must still
    reject an impossible choice. Auxiliary timing batches are left alone.
    """
    from home_base_mixed_scope import eligible
    from home_base_turn import questions

    from ldm.home_base_scope import _channels, _norm

    if len(rows) != 4 or not eligible(room, text):
        return rows
    expected = questions(room, text)
    if rows != [(item["state"], item["question"]) for item in expected]:
        raise ValueError("different_mixed_batch")
    (index,) = [i for i, item in enumerate(expected) if "backlight_on" in item["codes"]]
    result = deepcopy(rows)
    state = result[index][0]
    state["可用功能"] = ["打开自身背光", "关闭自身背光", "按路号闭合或断开触点"]
    state["用户指定路号"] = _channels(_norm(text), room)
    return result


def variant(kit, parent, *, typed, capabilities=False):
    if type(typed) is not bool:
        raise ValueError("invalid_contact_view")
    if type(capabilities) is not bool or (typed and capabilities):
        raise ValueError("incompatible_contact_views")
    service.session_key(kit, parent)
    if capabilities:
        return sha(encoded([VERSION, kit, parent, "endpoint.capabilities.v2"]))
    return sha(encoded([VERSION, kit, parent, typed]))


def wrap(build, score, vote, *, kit, parent, typed=False, capabilities=False):
    """Use only with the verified, serial reviewed-room builder and its matching model."""
    key = variant(kit, parent, typed=typed, capabilities=capabilities)

    def propose(source, record):
        room = from_snapshot(
            record["room"], record["snapshot"], registered_scenes=tuple(record.get("registered_scenes", ()))
        )
        text = record["text"]
        batches = []

        def ask(rows):
            if capabilities and not batches:
                actual = capability_role(room, text, rows)
            else:
                actual = typed_role(room, text, rows) if typed else rows
            pin = sha(encoded(actual))
            result = score(actual)
            if sha(encoded(actual)) != pin:
                raise ValueError("mutated_contact_questions")
            batches.append(pin)
            return result

        plan, n, scopes = build(ask)(source, record)
        if len(batches) != n + scopes:
            raise ValueError("unbound_contact_scores")
        result, findings = confirm(plan, room, text, record["registered_rooms"], vote)
        bound = sha(encoded([key, source, record, plan, batches, findings, result]))
        return dict(result, request_binding=bound), n, scopes

    return propose
