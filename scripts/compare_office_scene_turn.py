"""Verify an employee's scene against its batch ledger and three independent gateway scans.

Use the original employee reply's office_scene metadata, message ID and sent_at (UTC
offset required) in employee-turn.private.json. Save the employee room read used
before submission in employee-before.private.json. before, changed and restored
are full independent scanner profiles, each with the .private.json suffix.
"""

import argparse
import json
import sqlite3
import sys
from contextlib import closing
from copy import deepcopy
from datetime import datetime
from pathlib import Path

from compare_office_property_turn import IncompleteObservation, counts, receipt_fields, room_snapshot

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugins" / "office-lamp"))
from office_scene_plan import catalog, prepare
from room_batch import child_id


def require_fields(record, fields):
    if any(type(record.get(k)) is not type(v) or record[k] != v for k, v in fields.items()):
        raise IncompleteObservation("receipt_or_registration_mismatch")


def baseline(first, employee_before, binding, registration, registry, scene_id):
    gateway, start, room, topology, before = first
    if registry["gateways"][registration["gateway_identity"]]["connection_id"] != gateway:
        raise IncompleteObservation("gateway_registration_mismatch")
    sampled = datetime.fromisoformat(employee_before["observed_at"])
    if sampled.utcoffset() is None or abs((sampled - start).total_seconds()) > 30:
        raise IncompleteObservation("observations_too_far_apart")
    require_fields(registration, {k: binding[k] for k in ("actor", "thread")})
    enrolled = registration["read_nodes"]
    if (
        registration["room_id"] != room
        or len(enrolled) != len(topology)
        or any(row["room_id"] != room for row in enrolled)
        or {row["node_id"]: row["product_type"] for row in enrolled} != topology
    ):
        raise IncompleteObservation("independent_room_differs_from_employee_inventory")

    (entry,) = (e for e in binding["registered_scenes"] if e["id"] == scene_id)
    recipe = {k: entry[k] for k in ("id", "name", "steps")}
    plan = prepare(recipe, registration, binding, employee_before)
    members = plan["members"]
    scopes = {step["targets"] for step in recipe["steps"]}
    addresses = set()
    for node, kind in topology.items():
        if kind == 3 and "room_lamps" in scopes:
            addresses.add((node, "power", None))
        elif kind == 6 and "room_curtains" in scopes:
            addresses.add((node, "position_percent", None))
        elif kind in (7, 13) and "room_contacts" in scopes:
            addresses.update((node, "channel_power", int(ch)) for ch in before[node]["channel_power"])
    if {(m["node_id"], m["property"], m["channel"]) for m in members} != addresses:
        raise IncompleteObservation("scene_does_not_cover_independently_discovered_members")
    if plan["revision"] != entry["revision"]:
        raise IncompleteObservation("different_registered_scene")
    expected = deepcopy(before)
    changes = {}
    for i, (member, observed) in enumerate(zip(members, plan["observations"], strict=True)):
        label, node, prop, channel, goal = (member[k] for k in ("label", "node_id", "property", "channel", "goal"))
        state = expected[node]
        initial = state[prop][str(channel)] if prop == "channel_power" else state[prop]
        if type(initial) is not type(observed) or initial != observed:
            raise IncompleteObservation("independent_and_employee_initial_values_differ")
        if prop == "position_percent":
            if state["target_position_percent"] != initial or list(topology.values()).count(6) != 1:
                raise IncompleteObservation("expected_one_settled_curtain")
            state["target_position_percent"] = goal
        if prop == "channel_power":
            state[prop][str(channel)] = goal
        else:
            state[prop] = goal
        if initial == goal:
            continue
        changes[i] = (label, prop, channel, initial, goal)
    proposal = dict(
        scene_id=scene_id,
        name=entry["name"],
        catalog_revision=catalog(binding)["revision"],
        plan_revision=plan["revision"],
        targets=len(members),
    )
    return proposal, expected, changes


def verify(profiles, employee_before, turn, binding, registration, registry, scene_id, db):
    first, changed, restored = map(room_snapshot, profiles)
    gateway, start, room, topology, before = first
    proposal, expected, changes = baseline(first, employee_before, binding, registration, registry, scene_id)
    if (
        any(scan[0] != gateway or scan[2:4] != (room, topology) for scan in (changed, restored))
        or restored[4] != before
        or changed[4] != expected
    ):
        raise IncompleteObservation("room_identity_change_or_incomplete_change_or_restoration")
    require_fields(turn, {k: binding[k] for k in ("actor", "thread")})
    header = db.execute(
        "SELECT code, created, plan, state FROM batches WHERE actor=? AND thread=? AND source=?",
        (turn["actor"], turn["thread"], turn["message"]),
    ).fetchone()
    if header is None or header[3] != "verified":
        raise IncompleteObservation("no_verified_employee_batch")
    code, created, saved_json, _ = header
    sent = datetime.fromisoformat(turn["sent_at"])
    sampled = datetime.fromisoformat(employee_before["observed_at"])
    if (
        sent.utcoffset() is None
        or not 0 < (sent - start).total_seconds() <= 30
        or not 0 <= (sent - sampled).total_seconds() <= 30
        or not sent.timestamp() <= created <= changed[1].timestamp()
        or not changed[1] < restored[1]
    ):
        raise IncompleteObservation("snapshots_do_not_bracket_employee_turn")
    saved = json.loads(saved_json)
    require_fields(saved["scene"], proposal)
    if saved["report"] != turn["office_scene"]:
        raise IncompleteObservation("web_reply_differs_from_ledger")
    receipts = {
        seq: json.loads(data) for seq, data in db.execute("SELECT seq,data FROM batch_items WHERE code=?", (code,))
    }
    if receipts.keys() != changes.keys():
        raise IncompleteObservation("missing_or_unexpected_child_receipt")
    rows = {row["label"]: row for row in employee_before["devices"]}
    for i, (label, prop, channel, initial, goal) in changes.items():
        if prop == "power":
            name = rows[label]["display_name"]
            fields = dict(
                status="power_observed",
                lamp_name=name,
                requested_power=goal,
                power_after=goal,
                model_action="turn_on" if goal else "turn_off",
            )
            if receipts[i].get("target_handle") != employee_before["lamp_bindings"][name].get("target_handle"):
                raise IncompleteObservation("lamp_handle_mismatch")
        else:
            fields = receipt_fields(label, prop, channel, initial, goal)
        fields.update(message=child_id(code, i), environment="office", executed=True, gateway_ack=True)
        require_fields(receipts[i], fields)
    written, targets = len(changes), proposal["targets"]
    for report in (turn["office_scene"], saved["report"]):
        require_fields(
            report,
            dict(
                status="verified",
                complete=True,
                targets=targets,
                at_goal=targets,
                initially_at_goal=targets - written,
                verified_writes=written,
                other_properties_unchanged=True,
            ),
        )
    return dict(
        status="scene_change_and_restore_verified" if written else "already_at_goal_no_writes",
        verified_writes=written,
        targets=targets,
        **counts(topology, before),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--scene-id", required=True)
    for name in ("binding", "registration", "registry"):
        parser.add_argument("--" + name, required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--ledger", type=Path, help="Original native office-room-batches.sqlite3 or a SQLite backup")
    mode.add_argument(
        "--baseline-only", action="store_true", help="Compare two observations before sending a request"
    )
    args = parser.parse_args()

    def read(name):
        return json.loads((args.directory / (name + ".private.json")).read_bytes())

    try:
        configs = [json.loads(p.read_bytes()) for p in (args.binding, args.registration, args.registry)]
        before, employee = read("before"), read("employee-before")
        if args.baseline_only:
            first = room_snapshot(before)
            proposal, _, changes = baseline(first, employee, *configs, args.scene_id)
            result = dict(
                status="matching_baselines_only",
                targets=proposal["targets"],
                expected_changes=len(changes),
                **counts(first[3], first[4]),
            )
        else:
            with closing(sqlite3.connect(args.ledger.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                db.execute("BEGIN")
                result = verify(
                    [before, read("changed"), read("restored")],
                    employee,
                    read("employee-turn"),
                    *configs,
                    args.scene_id,
                    db,
                )
    except (
        sqlite3.Error,
        OSError,
        KeyError,
        IndexError,
        ValueError,
        TypeError,
        AttributeError,
        OverflowError,
    ) as exc:
        print(
            json.dumps(
                dict(
                    status="incomplete",
                    reason=str(exc)
                    if isinstance(exc, IncompleteObservation)
                    else "invalid_or_unavailable_evidence",
                )
            )
        )
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
