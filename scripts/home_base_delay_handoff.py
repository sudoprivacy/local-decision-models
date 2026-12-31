"""Offline handoff from a verified room reply to a local delayed-power reviewer.

The room receipt always remains intact. Only an explicit mentor route can
produce a separate, non-executing preview. The host provides trusted model
and catalog pins. Digests bind data, they do not authorize a timer or a write.
"""

from __future__ import annotations

from dataclasses import astuple

import home_base_delay_audit as audit
import home_base_delay_trace as trace
import home_base_room_service as room
from home_base_prepare import encoded, sha

VERSION = "home.offline.room-delay-handoff.v1"


def _require(value):
    if not value:
        raise ValueError("unverified_delayed_handoff")


def _review(catalog, source, text, raw, reviewed, checkpoint):
    seen = set()
    audit._record(raw, seen, reviewed=False)
    audit._record(reviewed, seen, reviewed=True)
    audit._check(raw, reviewed, checkpoint)
    groups, original, canonical = trace._questions(catalog, text)
    source.verify(groups, text, raw)
    plan = reviewed["proposals"]["agree"]
    step = audit._plan(plan)
    if step is None:
        return None
    target, operation, seconds, *held = step
    _require(reviewed["review"] == "once")
    _require(set(canonical.names) == {target, *held})
    # Re-check both name views, exact duration and room using the existing
    # validator. Only the agreed model proposal can supply the requested action.
    actions = tuple(
        operation.removeprefix("delay_") if name == target else "preserve" for name in canonical.names
    )
    proposal = trace.local._plan(original, canonical, tuple(catalog["registered_rooms"]), actions)
    _require(proposal is not None and len(proposal.steps) == 1)
    (command,) = proposal.steps
    _require((command.target, command.action, command.value) == (target, operation, seconds))
    _require(sorted(proposal.preserve) == held)
    return plan


def bind(path, *, kit, source, checkpoint, compare):
    """Compose with the local paired reviewer, using its candidate only.

    The callback takes the original text and returns the unmodified raw,
    reference and candidate records from delay_semantics.paired. Never retry
    through the reference after a rejection. A missing preview leaves the
    upstream route unchanged.
    """
    _require(type(source) is trace.Source and source.contrast is True and callable(compare))
    _require(all(audit._digest(v) for v in astuple(source)[:-1]))
    _require(type(checkpoint) is tuple and len(checkpoint) == 2 and all(map(audit._digest, checkpoint)))
    key = room.session_key(kit, source.catalog_pin, registered_names=True, lamp_sets=True, room_options=True)
    catalog = room.catalog(path, source.catalog_pin)
    pin = sha(encoded([VERSION, key, astuple(source), checkpoint]))

    def follow(request, answer):
        room._validate(request, key, lamp_sets=True)
        room.unpack(request, answer)
        if answer["plan"]["route"] != "mentor":
            return None
        room._current(path, source.catalog_pin)
        text = request["text"]
        try:
            original, canonical = trace.local.spellings(catalog, room._registered_names(catalog), text)
        except ValueError:
            return None
        seconds = trace.local.roles.seconds(original.room, original.text)
        if seconds is None or seconds != trace.local.roles.seconds(canonical.room, canonical.text):
            return None
        before = answer["binding"]
        raw, _, reviewed = compare(text)
        room._current(path, source.catalog_pin)
        room._validate(request, key, lamp_sets=True)
        _require(room.unpack(request, answer)["binding"] == before)
        proposal = _review(catalog, source, text, raw, reviewed, checkpoint)
        if proposal is None:
            return None
        return dict(
            schema=VERSION,
            binding=sha(encoded([pin, before, reviewed["request_binding"], proposal])),
            room_binding=before,
            delay_binding=reviewed["request_binding"],
            mode="advice",
            proposal=proposal,
            scheduled=False,
            executed=False,
            cloud=False,
        )

    return follow
