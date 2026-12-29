"""Offline-only comparison of immutable power confirmations on synthetic lamps."""

from home_base_named_confirmation import ARMS, questions

from ldm.mentor import joint_power, power_binding


def _answer(batch, row):
    """Read both winners and reject a different prompt, order or rounded tie."""
    import hashlib
    import json
    import math

    digest = hashlib.sha256(json.dumps(batch, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if (
        type(row) is not dict
        or set(row) != {"h", "votes", "ms"}
        or row["h"] != digest
        or type(row["ms"]) not in (float, int)
        or not 0 <= row["ms"] <= 15000
        or type(row["votes"]) is not list
        or len(row["votes"]) != 2
    ):
        raise ValueError("invalid_confirmation_receipt")
    votes = []
    for result in row["votes"]:
        if type(result) is not list or len(result) != 2:
            raise ValueError("invalid_confirmation_score")
        choice, confidence = result
        if (
            choice not in ("power", "other", None)
            or type(confidence) not in (float, int)
            or not math.isfinite(confidence)
            or not 0.5 <= confidence <= 1
            or (choice is None and confidence != 0.5)
        ):
            raise ValueError("invalid_confirmation_score")
        votes.append(choice if confidence > 0.5 else None)
    return power_binding.decision(votes)


def review(text, states, *, source, arm, scores):
    """Verify the entire ballot set, including off lamps the model should leave alone."""
    if (
        type(states) is not dict
        or any(type(value) is not bool for value in states.values())
        or arm not in ARMS
        or type(scores) is not dict
    ):
        raise ValueError("incomplete_confirmation_set")
    names = joint_power._targets(text, tuple(states))
    pending = {name for name in names if states[name] is False}
    if scores.keys() != pending:
        raise ValueError("incomplete_confirmation_set")
    if arm == "current" and len(pending) == 2 and scores[names[0]] != scores[names[1]]:
        raise ValueError("conflicting_anonymous_receipts")
    return {
        name: _answer(questions(text, states, name, source=source, arm=arm), scores[name])
        for name in names
        if name in pending
    }


def project(room, text, proposal, request, reply, *, registered_rooms, source, arm, scores):
    """Offline-only counterfactual. Only an exact power-on + preserve agreement is in scope.

    The former prompt had no target; evaluate it once on the selected device.
    Named variants must also reject turning on the preserved lamp when off.
    An already lit peer is never presented to the model as unlit.
    """
    from home_base_office_power import PowerCase
    from home_base_office_power import project as original

    case = original(room, text, proposal, request, reply, registered_rooms=registered_rooms)
    states = {n: power for n, power, _, _ in case.before}
    votes = review(text, states, source=source, arm=arm, scores=scores)
    if case.status == "withheld":
        return case
    if case.status != "power_keep" or len(case.members) != 1 or case.members[0][1] is not True:
        return PowerCase("not_applicable")
    ((name, _),) = case.members
    if votes[name] != "power":
        return PowerCase("unconfirmed_target")
    if arm != "current" and any(vote != "other" for n, vote in votes.items() if n != name):
        return PowerCase("unconfirmed_preservation")
    return case


def confirmed_cases(inputs, proposals, reviews, receipts, *, source, arm):
    """Validate four aligned offline streams before opening a fixture socket."""
    from math import isfinite

    from home_base_lamp_rehearsal import _rows
    from home_base_prepare import encoded, sha

    from ldm.home_base_yeelight import from_snapshot
    from ldm.mentor.native_power import SCHEMA

    streams = [_rows(*spec) for spec in (inputs, proposals, reviews, receipts)]
    if len({len(s) for s in streams}) != 1:
        raise ValueError("incomplete_confirmation_batch")
    batch, seen, bindings = [], set(), set()
    for record, trial, peer, scores in zip(*streams, strict=True):
        required = {"room", "text", "snapshot", "registered_rooms"}
        if (
            type(record) is not dict
            or not required <= record.keys() <= required | {"registered_scenes"}
            or type(record.get("registered_scenes", [])) is not list
            or type(record["registered_rooms"]) is not list
            or record["room"] not in record["registered_rooms"]
            or type(trial) is not dict
            or set(trial)
            != {"trial", "record", "location_checked", "location_withheld", "location_ms", "plan"}
            or trial["trial"] != "home.offline.place-preview.v1"
            or trial["record"] != sha(encoded(record))
            or trial["location_checked"] is not True
            or trial["location_withheld"] is not False
            or type(trial["location_ms"]) not in (int, float)
            or not isfinite(trial["location_ms"])
            or trial["location_ms"] < 0
            or type(trial["plan"]) is not dict
            or trial["plan"].get("route") != "write"
            or type(peer) is not dict
            or set(peer) != {"request", "reply"}
            or type(peer["request"]) is not dict
            or peer["request"].get("schema") != SCHEMA
        ):
            raise ValueError("invalid_confirmation_row")
        room = from_snapshot(
            record["room"], record["snapshot"], registered_scenes=tuple(record.get("registered_scenes", ()))
        )
        req, plan, text = peer["request"], trial["plan"], record["text"]
        case = project(
            room,
            text,
            plan,
            req,
            peer["reply"],
            registered_rooms=tuple(record["registered_rooms"]),
            source=source,
            arm=arm,
            scores=scores,
        )
        if req["request_id"] in seen or plan["request_binding"] in bindings:
            raise ValueError("repeated_confirmation")
        seen.add(req["request_id"])
        bindings.add(plan["request_binding"])
        batch.append((case, text, plan["inference_ms"], req["request_id"]))
    yield from batch
