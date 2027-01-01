"""Serve sealed four-lamp proposals to local simulation clients.

The trusted loader supplies the parent engine, its verified identity and an
ordered readout. The employee supplies only text. No account, gateway,
scheduler or review authority is part of this service.
"""

from dataclasses import dataclass
from threading import Lock
from typing import Callable

import home_base_lamp_package as package
import home_base_room_service as service
from home_base_lamp_turn_plan import binding

from ldm import home_base as home
from ldm import home_base_yeelight as yeelight

VERSION = "home.lamp.room.preview.v2"


def identity(parent, digest, catalog):
    # Reuse pin validation, but never share the general room planner's socket.
    service.session_key(parent, digest)
    return service.wire.digest([VERSION, package.VERSION, parent, digest, catalog])


def _room(doc):
    return yeelight.from_snapshot(
        doc["room"], doc["snapshot"], registered_scenes=tuple(doc.get("registered_scenes", ()))
    )


def _translate(plan, expected, catalog):
    if (
        type(plan) is not dict
        or plan.get("schema") != home.VERSION
        or plan.get("request_binding") != expected
        or plan.get("route") not in ("write", "stop")
    ):
        raise ValueError("invalid_lamp_proposal")
    wire_plan = dict(plan, schema="home.turn.experiment.v1")
    service._advice(wire_plan)
    if plan["route"] == "write":
        steps = plan["steps"]
        names = [s["device"] for s in steps] + plan["preserve"]
        if (
            len(names) != 2
            or not set(names) <= set(catalog)
            or any(s["operation"] not in ("on", "off", "brightness") for s in steps)
            or sum(s["operation"] == "brightness" for s in steps) > 1
        ):
            raise ValueError("unsupported_lamp_proposal")
    # The native signed score requires integral milliseconds. Round only
    # validated finite, nonnegative numbers, before binding the wire answer.
    wire_plan["inference_ms"] = round(plan["inference_ms"])
    return wire_plan


@dataclass(frozen=True)
class Session:
    kit: str
    key: str
    respond: Callable[[dict], dict]

    def listen(self, directory, *, seconds, requests):
        from home_base_preview_worker import listen

        def handle(conn):
            service.wire.check_peer(conn)
            conn.settimeout(2)
            service.wire.send(conn, self.respond(service.wire.receive(conn)))

        listen(directory, self.key, handle, seconds=seconds, requests=requests)


def build(path, catalog_pin, *, raw, digest, parent, catalog, head, score):
    """Build once per dedicated engine. Keep observations outside the 9B prompt."""
    planner = package.restore(raw, digest, parent=parent, catalog=catalog)
    source = service.catalog(path, catalog_pin)
    room = _room(source)
    binding(room, "contract", catalog)
    registered = tuple(source["registered_rooms"])
    kit = identity(parent, digest, catalog)
    key = service.session_key(kit, catalog_pin, registered_names=True, lamp_sets=True, room_options=True)
    engine_lock = Lock()

    def propose(original, record):
        # A gateway alias would change the names on which these heads were trained.
        if record["snapshot"] != original["snapshot"]:
            raise ValueError("untrained_catalog_spelling")
        text = record["text"]
        expected = binding(room, text, catalog)
        with engine_lock:
            plan = planner.propose(room, text, head=head, score=score, registered_rooms=registered)
        return _translate(plan, expected, catalog), 1, 0

    respond = service.responder(key, path, catalog_pin, propose, registered_names=True, lamp_sets=True)
    return Session(kit, key, respond)
