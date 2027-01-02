"""Serve a second, independently bound room plan over the existing private review pipe.

The original reviewer receives neither these choices nor the planner packet.
This process has no field credentials and confers no permission.
"""

import argparse
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic

import home_base_lamp_session as lamps
import home_base_office_room as office
import home_base_room_service as service

from ldm.mentor import native_power, nine_wire, office_preview, room_client

FLAGS = dict(registered_names=True, lamp_sets=True, room_options=True)
SOURCE = "home.room.mixed.v1"
GUARDED_SOURCE = "home.room.mixed.v2"
LIGHTING_SOURCE = "home.room.mixed.v3"


def project(doc, text, plan, scope_batches, *, guarded, lighting=False):
    """Re-derive the eligible shape after session validation, including for private audits."""
    if type(lighting) is not bool or (lighting and not guarded):
        raise ValueError("invalid_lighting_contract")
    source_name = LIGHTING_SOURCE if lighting else GUARDED_SOURCE if guarded else SOURCE
    evidence = dict(source=source_name, reason="ineligible")
    steps, keep = plan["steps"], plan["preserve"]
    power = (
        not keep
        and len(steps) == 2
        and {s["operation"] for s in steps} in ({"brightness", "off"}, {"brightness", "on"})
    )
    protect = guarded and len(keep) == len(steps) == 1 and steps[0]["operation"] == "brightness"
    switches = (
        lighting
        and not keep
        and len(steps) == 2
        and all(set(s) == {"device", "operation"} and s["operation"] in ("on", "off") for s in steps)
    )
    mentioned = {n for n in nine_wire.LAMPS if n in text}
    if (
        plan["route"] == "write"
        and not scope_batches
        and (power or protect or switches)
        and len(mentioned) == 2
        and lamps._grounded(doc, text, plan, True)
        and {s["device"] for s in steps} | set(keep) == mentioned
    ):
        evidence = dict(
            source=source_name,
            steps=steps,
            inference_ms=plan["inference_ms"],
            request_binding=plan["request_binding"],
        )
        if guarded:
            evidence["preserve"] = keep
    return evidence


def reviewer(*, source, kit_pin, catalog_pin, ask):
    """Use one private, pinned local catalog. The caller cannot select a file or a model."""
    service.session_key(kit_pin, catalog_pin, **FLAGS)
    catalog = service.catalog(source, catalog_pin)
    devices = catalog["snapshot"]["devices"]
    lights = [d for d in devices if d["product_type"] == 3]
    if len(lights) != 4 or {d["display_name"]: d["label"] for d in lights} != nine_wire.LAMPS:
        raise ValueError("different_lamp_directory")

    def review(data):
        start = monotonic()
        pins = dict(kit=kit_pin, catalog=catalog_pin, labels=nine_wire.LAMPS)
        lighting = type(data) is dict and data.get("mixed_plan") == dict(pins, contract=LIGHTING_SOURCE)
        guarded = lighting or (
            type(data) is dict and data.get("mixed_plan") == dict(pins, contract=GUARDED_SOURCE)
        )
        if type(data) is not dict or (not guarded and data.get("mixed_plan") != pins):
            raise ValueError("unbound_mixed_request")
        request = {k: v for k, v in data.items() if k != "mixed_plan"}
        frame = native_power._validate(request)
        observed = datetime.fromisoformat(frame["observed_at"])
        if observed.tzinfo is None or not 0 <= (datetime.now(UTC) - observed).total_seconds() <= 5:
            raise ValueError("stale_observation")
        text = frame["text"]
        packet, answer = ask(text)
        doc, plan = office.session_advice(packet, answer, text, source, catalog_pin, kit_pin, **FLAGS)
        if not 0 <= (datetime.now(UTC) - observed).total_seconds() <= 5:
            raise ValueError("stale_observation")
        evidence = project(doc, text, plan, answer["scope_batches"], guarded=guarded, lighting=lighting)
        native_power._validate(request)
        return dict(
            schema=native_power.SCHEMA,
            request_id=request["request_id"],
            observed_at=request["observed_at"],
            binding=native_power._binding(data),
            executed=False,
            review=None,
            evidence=evidence,
            elapsed_ms=round((monotonic() - start) * 1000),
        )

    return review


def main():
    import sys

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--catalog-sha256", required=True)
    parser.add_argument("--kit-sha256", required=True)
    parser.add_argument("--preview-kit-sha256", help="Preserve a separate synthetic-room preview worker")
    args = parser.parse_args()
    if not args.directory.is_absolute():
        parser.error("Expected an absolute worker directory")

    def ask(text):
        return service.ask_with_packet(args.directory, args.kit_sha256, args.catalog_sha256, text, **FLAGS)

    review = reviewer(source=args.catalog, kit_pin=args.kit_sha256, catalog_pin=args.catalog_sha256, ask=ask)
    preview = (
        room_client.planner(args.directory, args.preview_kit_sha256, delay_review=True, timeline=True)
        if args.preview_kit_sha256
        else None
    )
    office_preview.serve(sys.stdin.buffer, sys.stdout.buffer, room_preview=preview, mixed=review)


if __name__ == "__main__":
    main()
