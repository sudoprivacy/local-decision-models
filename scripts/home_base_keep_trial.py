"""Offline comparison of one power change plus an explicit keep, using frozen model outputs.

Only test inputs, never permissions. The caller pins the two 9B runs, the pair
and historical review exchanges and the blind reviewer export independently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from hashlib import sha256
from string import hexdigits

import home_base_turn as turn
from home_base_channel_referee import _input
from home_base_office_power import baseline, frame, project
from home_base_plan_coverage import _read, encoded

from ldm.mentor import native_power


@dataclass(frozen=True)
class Trial:
    reason: str
    proposed: tuple = field(default=(), repr=False)
    confirmed: tuple = field(default=(), repr=False)
    keep: tuple = field(default=(), repr=False)

    @property
    def agreed(self):
        return self.reason == "agreed"


def _ordinary(exchange, pair):
    """Validate the historical transport envelope before testing the original parser."""
    request, reply = exchange
    first, _ = pair
    if (
        type(request) is not dict
        or set(request) != set(first) - {"pair_only"}
        or any(request[k] != first[k] for k in ("text", "schema"))
        or frame(request["lamps"]) != baseline()
        or type(request["request_id"]) is not str
        or len(request["request_id"]) != 32
        or not all(c in hexdigits.lower() for c in request["request_id"])
        or request["request_id"] == first["request_id"]
        or type(request["observed_at"]) is not str
        or datetime.fromisoformat(request["observed_at"]).tzinfo is None
        or type(reply) is not dict
        or set(reply) != set(pair[1])
        or any(reply[k] != request[k] for k in ("schema", "request_id", "observed_at"))
        or reply["executed"] is not False
        or type(reply["elapsed_ms"]) is not int
        or not 0 <= reply["elapsed_ms"] <= 15000
        or reply["binding"] != native_power._binding(request)
    ):
        raise ValueError("wrong_historical_review")


def compare(record, first, second, pair, ordinary, blind) -> Trial:
    """Require agreement on both roles; a blind veto cannot create a new action."""
    room, text = _input(record), record["text"]
    devices = {d.name: d for d in room.devices}
    binding = turn.binding(room, text)
    digest = sha256(encoded(record)).hexdigest()
    decisions, cases = [], []
    for receipt in (first, second):
        decisions.append(_read(receipt, devices, text, digest, binding, "intent"))
        cases.append(
            project(room, text, receipt["plan"], *pair, registered_rooms=tuple(record["registered_rooms"]))
        )
    key, vote, ms = blind
    if (
        key != sha256(text.encode()).hexdigest()
        or type(ms) is not int
        or ms < 0
        or (
            vote is not None
            and (
                type(vote) is not dict
                or set(vote) != {"target", "power"}
                or type(vote["power"]) is not bool
                or type(vote["target"]) is not str
                or vote["target"] not in devices
                or devices[vote["target"]].kind != "lamp"
            )
        )
    ):
        raise ValueError("wrong_blind_review")
    if ordinary is not None:
        _ordinary(ordinary, pair)
    if (ordinary is not None) != (decisions[0].route == "write"):
        raise ValueError("missing_or_unexpected_control_arm")
    if any(d.route not in ("write", "stop") for d in decisions):
        raise ValueError("not_power_or_stop")
    for receipt, decision in zip((first, second), decisions, strict=True):
        if decision.route == "write" and (
            len(decision.steps) != 1
            or decision.steps[0][1] not in ("on", "off")
            or len(decision.preserve) != 1
            or receipt["withdrawn"]
        ):
            raise ValueError("not_one_power_one_keep")
    if decisions[0].route == "stop":
        return Trial("stopped")
    if cases[0].status != "power_keep":
        return Trial("pair_declined")
    (target,) = cases[0].members
    keep = decisions[0].preserve
    if vote != {"target": target[0], "power": target[1]}:
        return Trial("blind_declined", target, keep=keep)
    if decisions[0] != decisions[1] or cases[0] != cases[1]:
        return Trial("confirmation_changed", target, keep=keep)
    return Trial("agreed", target, cases[1].members[0], keep)
