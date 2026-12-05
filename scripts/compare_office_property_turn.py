"""Check an employee property change and restore against independent gateway profiles."""

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from compare_lamp_observations import IncompleteObservation, observation

PROPERTY_ACTIONS = {"brightness_percent": ("dim", "brighten"), "color_temperature_kelvin": ("warmer", "cooler"),
                    "backlight_on": ("backlight_off", "backlight_on")}


def room_snapshot(profile):
    connection, observed, lamps = observation(profile)
    rooms = profile["mosswork_setup"]["rooms"]
    if len(rooms) != 1 or profile["mosswork_setup"]["needs_review"]:
        raise IncompleteObservation("expected_one_resolved_office_room")
    room = rooms[0]
    topology = {}
    for row in room["read_nodes"]:
        node, kind = row["node_id"], row["product_type"]
        if (type(node) is not int or not 0 < node < 2**64 or type(kind) is not int
                or node in topology or row["room_id"] != room["room_id"]):
            raise IncompleteObservation("invalid_room_binding")
        topology[node] = kind
    states = {}
    for device in profile["collections"]["nodes"]:
        ref = device["ref"]
        node = int(ref.rsplit("/", 1)[-1])
        kind = device["product_type"]
        if (ref != f"{connection}/2/{node}" or device["node_type"] != 2 or node in states
                or device["online"] is not True or topology.get(node) != kind):
            raise IncompleteObservation("incomplete_room_observation")
        state = device["state"]
        if kind == 3:
            power, level, kelvin = lamps[ref]
            values = {"power": power, "brightness_percent": level, "color_temperature_kelvin": kelvin}
        elif kind in (7, 13):
            channels = state["channel_power"]
            if (not isinstance(channels, dict) or not channels or type(state.get("backlight_on")) is not bool
                    or any(k not in ("1", "2", "3", "4", "5", "6") or type(v) is not bool
                           for k, v in channels.items()) or (kind == 7 and set(channels) != {"1", "2"})):
                raise IncompleteObservation("incomplete_channels_or_backlight")
            values = {"channel_power": channels, "backlight_on": state["backlight_on"]}
        elif kind == 6:
            values = {k: state[k] for k in ("position_percent", "target_position_percent", "travel_calibrated")}
            if (values["travel_calibrated"] is not True or
                    any(type(values[k]) is not int or not 0 <= values[k] <= 100
                        for k in ("position_percent", "target_position_percent"))):
                raise IncompleteObservation("incomplete_curtain")
        elif kind == 138:
            # Changing lux or motion can be a physical consequence of the lamp test.
            values = {}
        else:
            raise IncompleteObservation("unrecognized_device_type")
        states[node] = values
    if states.keys() != topology.keys():
        raise IncompleteObservation("missing_room_node")
    return connection, observed, room["room_id"], topology, states


def expected_change(states, node, prop, goal, channel, topology):
    state = states[node]
    if prop == "channel_power":
        channels = state.get(prop, {})
        if type(channel) is not int or str(channel) not in channels or type(goal) is not bool:
            raise IncompleteObservation("invalid_contact_or_channel")
        initial = channels[str(channel)]
        update = {prop: {**channels, str(channel): goal}}
    elif prop == "position_percent":
        # The curtain service identifies its single bound motor without a label in its receipt.
        initial = state.get(prop)
        if (channel is not None or list(topology.values()).count(6) != 1 or initial is None
                or initial != state["target_position_percent"] or type(goal) is not int or not 0 <= goal <= 100):
            raise IncompleteObservation("expected_one_settled_curtain")
        update = {prop: goal, "target_position_percent": goal}
    else:
        initial = state.get(prop)
        if (channel is not None or prop not in PROPERTY_ACTIONS or initial is None or type(goal) is not type(initial)
                or (prop != "backlight_on" and state.get("power") is not True)):
            raise IncompleteObservation("expected_a_change_to_one_supported_property")
        update = {prop: goal}
    if initial == goal:
        raise IncompleteObservation("expected_an_actual_change")
    return initial, {**states, node: {**state, **update}}


def receipt_fields(label, prop, channel, start, end):
    if prop == "channel_power":
        return dict(status="contact_observed", label=label, channel=channel, requested_closed=end,
                    contact_before=start, contact_after=end, other_contacts_unchanged=True,
                    model_action="close_contact" if end else "open_contact")
    if prop == "position_percent":
        return dict(status="position_observed", requested_position=end, position_before=start,
                    position_after=end, target_after=end, model_action="set_position")
    lower, higher = PROPERTY_ACTIONS[prop]
    return dict(status="property_observed", label=label, property=prop, requested_value=end,
                property_before=start, property_after=end, other_properties_unchanged=True,
                model_action=higher if end > start else lower)


def verify(profiles, turns, registration, registry, label, prop, goal, channel=None):
    before, changed, restored = map(room_snapshot, profiles)
    connection, _, room, topology, states = before
    if (registry["gateways"][registration["gateway_identity"]]["connection_id"] != connection
            or any(item[0] != connection or item[2:4] != (room, topology) for item in (changed, restored))
            or not before[1] < changed[1] < restored[1]):
        raise IncompleteObservation("gateway_room_inventory_or_chronology_changed")
    enrolled = registration["read_nodes"]
    if (len(enrolled) != len(topology) or any(row["room_id"] != room for row in enrolled)
            or {row["node_id"]: row["product_type"] for row in enrolled} != topology):
        raise IncompleteObservation("independent_room_differs_from_employee_inventory")
    nodes = [row["node_id"] for row in enrolled if row["label"] == label]
    if len(nodes) != 1:
        raise IncompleteObservation("invalid_or_ambiguous_property")
    initial, expected = expected_change(states, nodes[0], prop, goal, channel, topology)
    if changed[4] != expected or restored[4] != states:
        raise IncompleteObservation("unexpected_change_or_incomplete_restoration")
    submitted = [datetime.fromisoformat(turn["sent_at"]) for turn in turns]
    if (any(t.utcoffset() is None for t in submitted) or
            not before[1] < submitted[0] <= changed[1] < submitted[1] <= restored[1]):
        raise IncompleteObservation("snapshots_do_not_bracket_both_employee_messages")
    receipts = [turn["receipt"] for turn in turns]
    if receipts[0]["message"] == receipts[1]["message"]:
        raise IncompleteObservation("reused_employee_message")
    for receipt, start, end in zip(receipts, (initial, goal), (goal, initial), strict=True):
        fields = receipt_fields(label, prop, channel, start, end)
        fields.update(environment="office", executed=True, gateway_ack=True)
        if (not isinstance(receipt["message"], str) or not receipt["message"]
                or any(type(receipt.get(k)) is not type(v) or receipt[k] != v for k, v in fields.items())):
            raise IncompleteObservation("employee_receipt_differs_from_independent_snapshots")
    return {"status": "independent_snapshots_match_employee_receipts", **counts(topology, states)}


def counts(topology, states):
    kinds = Counter(topology.values())
    return {"devices": len(topology), "lights": kinds[3], "curtains": kinds[6], "sensors": kinds[138],
            "backlights": kinds[7] + kinds[13],
            "contacts": sum(len(state.get("channel_power", {})) for state in states.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("baseline").add_argument("profile", type=Path)
    check = modes.add_parser("check")
    check.add_argument("directory", type=Path)
    check.add_argument("--registration", type=Path, required=True, help="Office Gateway status.json")
    check.add_argument("--registry", type=Path, required=True, help="Independent scanner gateways.private.json")
    check.add_argument("--label", required=True, help="Employee service label")
    check.add_argument("--property", required=True)
    check.add_argument("--channel", type=int, help="One-based channel for channel_power")
    check.add_argument("--value", type=json.loads, required=True)
    args = parser.parse_args()
    try:
        if args.mode == "baseline":
            _, observed, _, topology, states = room_snapshot(json.loads(args.profile.read_bytes()))
            result = {"status": "baseline_only", "observed_at": observed.isoformat(), **counts(topology, states)}
        else:
            names = ("before", "toggled", "restored", "apply-receipt", "restore-receipt")
            raw = [(args.directory / f"{name}.private.json").read_bytes() for name in names]
            samples = list(map(json.loads, raw))
            result = verify(samples[:3], samples[3:], json.loads(args.registration.read_bytes()),
                            json.loads(args.registry.read_bytes()), args.label, args.property, args.value, args.channel)
            result["sample_sha256"] = {name: hashlib.sha256(value).hexdigest()
                                       for name, value in zip(names, raw, strict=True)}
    except (OSError, KeyError, IndexError, ValueError, TypeError, AttributeError, OverflowError) as exc:
        reason = str(exc) if isinstance(exc, IncompleteObservation) else "invalid_or_unavailable_evidence"
        print(json.dumps({"status": "incomplete", "reason": reason}))
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
