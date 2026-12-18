"""Absolute writes to individually commissioned Yeelight relay and panel contacts."""

import hashlib
import json
import math
import os
import re
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path

from lamp_score_receipt import policy_context, verify_channel
from site_lamp_status import registered_reader

from ldm.contracts import DomainError
from ldm.site_approval import approval_active
from ldm.yeelight import exchange

TYPES = {7: ("双路继电器", "p", 2), 13: ("开关面板", "sp", 6)}
# Check every quarter second during the typical mesh reporting interval.
# Offset zero always performs a fresh read, even if persisting the ACK took time.
READBACK_OFFSETS_SECONDS = (0, 0.1, *(n / 4 for n in range(1, 17)), 4.5, 5, 5.5, 6)
READ_ERRORS = (OSError, DomainError, ValueError, TypeError, KeyError)


# A scene may be waiting for more devices than the gateway can serve at
# once. Bound actual contact/indicator I/O across handler threads. Release
# every slot before waiting for the mesh or acquiring the ledger writer.
NODE_IO_LIMIT = 3
_NODE_IO = threading.BoundedSemaphore(NODE_IO_LIMIT)


def channel_policy_path(config):
    folder = Path(os.environ["PROGRAMDATA"]) / "LocalDecisionModels/channels"
    if "channel_registration" not in config:
        return folder / "policy.private.json"
    parent = config["channel_registration"]
    if not isinstance(parent, str) or not re.fullmatch("[0-9a-f]{64}", parent) or parent != config.get("approval_digest"):
        raise ValueError("Contact registration must identify the approved room")
    return folder / f"room-{parent}.private.json"


def channel_policy(config):
    path = channel_policy_path(config)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != config["channel_policy_sha256"]:
        raise PermissionError("Contact policy changed")
    return validate_channel_policy(config, json.loads(raw))


def validate_channel_policy(config, policy):
    if "channel_registration" in config:
        active = (config.get("grant_lifetime") == "until_revoked" and approval_active(config)
                  and policy.get("parent_approval_sha256") == config["channel_registration"] == config["approval_digest"]
                  and "expires_at" in policy and policy["expires_at"] is None)
    else:
        expiry = policy.get("expires_at")
        active = (type(expiry) in (int, float) and math.isfinite(expiry)
                  and type(config.get("expires_at")) in (int, float)
                  and time.time() < min(config["expires_at"], expiry))
    if (
        any(policy[k] != config[k] for k in ("actor", "thread"))
        or not active
        or not isinstance(policy["gateway_identity"], str)
        or not policy["gateway_identity"]
        or not isinstance(policy["contacts"], list)
        or not 1 <= len(policy["contacts"]) <= 384
    ):
        raise PermissionError("Invalid contact policy scope")
    for name, key in (("web_key", "web_key_file"), ("web_score_key", "channel_web_score_key_file")):
        secret = Path(config[key]).read_bytes().strip()
        if len(secret) < 32 or hashlib.sha256(secret).hexdigest() != policy[name + "_sha256"]:
            raise PermissionError("Contact credential differs from enrollment")
    aliases, physical = set(), set()
    node_bindings = {}
    for row in policy["contacts"]:
        pt, number = row["product_type"], row["channel"]
        if (
            type(pt) is not int
            or pt not in TYPES
            or type(number) is not int
            or not 1 <= number <= TYPES[pt][2]
            or not isinstance(row.get("node_channels"), list)
            or not all(type(ch) is int and 1 <= ch <= TYPES[pt][2] for ch in row["node_channels"])
            or row["node_channels"] != sorted(set(row["node_channels"]))
            or number not in row["node_channels"]
            or (pt == 7 and row["node_channels"] != [1, 2])
            or type(row["room_id"]) is not int
            or row["room_id"] < 0
            or type(row["node_id"]) is not int
            or not 0 < row["node_id"] < 2**64
            or not re.fullmatch(TYPES[pt][0] + r"[1-9][0-9]?", row["label"])
            or not isinstance(row.get("load"), str)
            or not row["load"].strip()
            or row.get("physical_target_confirmed") is not True
            or row.get("manual_control") not in ("wall", "app")
        ):
            raise PermissionError("Contact or connected load has not been commissioned")
        alias, target = (row["label"], number), (row["node_id"], number)
        if alias in aliases or target in physical:
            raise PermissionError("Ambiguous contact")
        binding = (row["room_id"], row["label"], pt, row["node_channels"])
        if node_bindings.setdefault(row["node_id"], binding) != binding:
            raise PermissionError("Inconsistent sibling contact registration")
        aliases.add(alias)
        physical.add(target)
    return policy


def read_contacts(reader, row):
    nodes = reader.query("gateway_get.node", row["node_id"])
    if len(nodes) != 1:
        raise ValueError("Ambiguous contact node")
    return contact_values(nodes[0], row)


def contact_values(node, row):
    if (
        type(node.get("id")) is not int
        or node["id"] != row["node_id"]
        or node.get("pt") != row["product_type"]
        or node.get("nt", 2) != 2
        or node.get("o") is not True
        or not isinstance(node.get("params"), dict)
    ):
        raise ValueError("Online contact node identity changed")
    _, suffix, limit = TYPES[row["product_type"]]
    params = node["params"]
    contacts = {wire: params[wire] for i in range(1, limit + 1) if (wire := f"{i}-{suffix}") in params}
    if set(contacts) != {f"{number}-{suffix}" for number in row["node_channels"]} or any(
        type(v) is not bool for v in contacts.values()
    ):
        raise ValueError("Incomplete contact observation")
    return contacts


def write_contact(reader, node_id, wire, goal):
    reply = exchange(
        reader.host,
        reader.port,
        {"id": 2, "method": "gateway_set.prop", "nodes": [{"nt": 2, "id": node_id, "set": {wire: goal}}]},
        reader.timeout,
    )
    return reply.get("result") == "ok"


def channel_turn(config, request, still_enrolled, *, connect=registered_reader, send=write_contact):
    if (
        not isinstance(request, dict)
        or request.keys() != {"actor", "thread", "message", "text", "advice"}
        or any(request[k] != config[k] for k in ("actor", "thread"))
        or not isinstance(request["message"], str)
        or not 0 < len(request["message"]) <= 200
        or not isinstance(request["text"], str)
        or not 1 <= len(request["text"]) <= 512
        or not still_enrolled()
    ):
        raise PermissionError("Request outside contact grant")
    policy = channel_policy(config)
    digest = config["channel_policy_sha256"]
    context = policy_context(request["actor"], request["thread"], request["message"], request["text"], digest)
    key = config["channel_web_score_key_file"]
    try:
        advice = verify_channel(key, request["advice"], context)
    except (ValueError, TypeError) as exc:
        raise PermissionError("Untrusted contact decision") from exc
    pt = 7 if advice["device_kind"] == "relay_channel" else 13
    number = advice["channel"]
    label = TYPES[pt][0] + str(advice["device_index"])
    row = next(
        (item for item in policy["contacts"] if (item["label"], item["channel"]) == (label, number)), None
    )
    if not row:
        raise PermissionError("No commissioned contact at the selected address")
    if "goal_closed" in advice:
        goal = advice["goal_closed"]
    else:
        match = re.fullmatch(
            rf"(?:请)?(闭合|断开)办公室(?:的)?{re.escape(label)}(?:的)?第{number}路(?:的)?(?:触点|接点)?[。！!]?",
            request["text"].strip(),
        )
        if not match:
            raise PermissionError("Legacy request does not name a commissioned contact")
        goal = match[1] == "闭合"
    wire = f"{number}-{TYPES[pt][1]}"
    result = dict(
        environment=config["environment"],
        message=request["message"],
        label=label,
        channel=number,
        requested_closed=goal,
        executed=False,
        model_action=advice["model_action"],
        model_ms=advice["inference_ms"],
    )
    binding = {**row, "gateway_identity": policy["gateway_identity"], "interface": config.get("interface")}

    def verify_grant():
        return still_enrolled() and channel_policy(config) == policy and bool(verify_channel(key, advice, context))

    def check_before(current):
        if current is not advice["contact_closed"]:
            return "state_changed"
        action = "keep" if goal == current else ("close_contact" if goal else "open_contact")
        if advice["model_action"] != action:
            return "action_held"

    return observed_node_turn(
        config, binding, request, context, wire, goal, result, connect, send, read_contacts,
        verify_grant, check_before, property_turn=False,
    )


def observed_node_turn(config, binding, request, context, wire, goal, result, connect, send,
                       read_values, verify_grant, check_before, *, property_turn):
    """Reserve the physical node once; retries only sample the existing transaction."""
    node = json.dumps([binding["gateway_identity"], binding["node_id"]])
    message = json.dumps([request[k] for k in ("actor", "thread", "message")])
    before_field = "property_before" if property_turn else "contact_before"
    after_field = "property_after" if property_turn else "contact_after"
    siblings = "other_properties_unchanged" if property_turn else "other_contacts_unchanged"
    observed = "property_observed" if property_turn else "contact_observed"
    with closing(sqlite3.connect(config["ledger"], timeout=15)) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS contact_turns (
            message TEXT PRIMARY KEY, node TEXT, context TEXT, expected TEXT, pending INTEGER, receipt TEXT)""")
        db.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS pending_contact_node ON contact_turns(node) WHERE pending=1"
        )
        db.execute("CREATE INDEX IF NOT EXISTS contact_node_history ON contact_turns(node)")
        db.execute("""CREATE TABLE IF NOT EXISTS node_write_timing (
            message TEXT PRIMARY KEY, dispatch_unix_ms INTEGER NOT NULL,
            ack_unix_ms INTEGER, matched_unix_ms INTEGER)""")
        db.execute("""CREATE TABLE IF NOT EXISTS node_readback_samples (
            message TEXT NOT NULL, started_unix_ms INTEGER NOT NULL, received_unix_ms INTEGER NOT NULL,
            target_matched INTEGER NOT NULL, all_matched INTEGER NOT NULL)""")
        scope = json.dumps(context)

        def finish():
            db.execute(
                "UPDATE contact_turns SET pending=?,receipt=? WHERE message=?",
                (int(result["status"] == "pending_reconciliation"), json.dumps(result), message),
            )

        def record_match(message_key):
            # Old operations may have no timing row. A later replay cannot reconstruct their dispatch.
            db.execute("UPDATE node_write_timing SET matched_unix_ms=? "
                       "WHERE message=? AND matched_unix_ms IS NULL", (round(time.time() * 1000), message_key))

        def sample(reader=None):
            with _NODE_IO:
                if reader is None:
                    reader = connect(binding)
                started_ms = round(time.time() * 1000)
                values = read_values(reader, binding)
                return values, started_ms, round(time.time() * 1000)

        def note_sample(key, reading, expected):
            values, started_ms, received_ms = reading
            db.execute("INSERT INTO node_readback_samples VALUES (?,?,?,?,?)",
                       (key, started_ms, received_ms, int(values[wire] == expected[wire]), int(values == expected)))

        def record_readback(reading, expected):
            note_sample(message, reading, expected)
            now = reading[0]
            result[after_field] = now[wire]
            result[siblings] = {k: v for k, v in now.items() if k != wire} == {
                k: v for k, v in expected.items() if k != wire
            }
            if now == expected:
                record_match(message)
                result.update(
                    status=observed, executed=True if result.get("gateway_ack") is True else None
                )

        # Different nodes share a SQLite writer. Read their initial state concurrently;
        # keep the last topology/state and grant checks together with dispatch below.
        def node_version():
            return db.execute("SELECT COALESCE(MAX(rowid),0) FROM contact_turns WHERE node=?", (node,)).fetchone()[0]

        def initial_values():
            try:
                with _NODE_IO:
                    return read_values(connect(binding), binding)
            except READ_ERRORS:
                return None

        version = node_version()
        existing = db.execute("SELECT 1 FROM contact_turns WHERE message=? OR (node=? AND pending=1) LIMIT 1",
                              (message, node)).fetchone()
        if not existing:
            before = initial_values()
        with db:
            db.execute("BEGIN IMMEDIATE")
            stored = db.execute(
                "SELECT context,expected,pending,receipt FROM contact_turns WHERE message=?", (message,)
            ).fetchone()
            if stored:
                if stored[0] != scope:
                    raise PermissionError("Message reused for another command or enrollment")
                result = json.loads(stored[3])
                if stored[2]:
                    try:
                        record_readback(sample(), json.loads(stored[1]))
                        finish()
                    except READ_ERRORS:
                        pass
                return result
            previous = db.execute(
                "SELECT message,context,expected,receipt FROM contact_turns WHERE node=? AND pending=1", (node,)
            ).fetchone()
            if previous and not property_turn:
                previous_key, previous_scope, previous_expected, previous_raw = map(json.loads, previous)
                same_contact = (
                    previous_key[:2] == [request["actor"], request["thread"]]
                    and previous_scope[1:] == context[1:]
                    and previous_raw.get("gateway_ack") is True
                    and previous_raw.get("channel") == binding["channel"]
                    and previous_raw.get("label") == binding["label"]
                    and previous_raw.get("requested_closed") is (not goal)
                    and previous_expected.get(wire) is (not goal)
                )
                if same_contact and verify_grant():
                    try:
                        reading = sample()
                        note_sample(previous[0], reading, previous_expected)
                        matched = reading[0] == previous_expected
                    except READ_ERRORS:
                        matched = False
                    if matched:
                        record_match(previous[0])
                        previous_raw.update(status=observed, executed=True, contact_after=not goal,
                                            other_contacts_unchanged=True)
                        db.execute("UPDATE contact_turns SET pending=0,receipt=? WHERE message=? AND pending=1",
                                   (json.dumps(previous_raw), previous[0]))
                        previous = None
            if previous:
                result["status"] = "previous_turn_unresolved"
                db.execute(
                    "INSERT INTO contact_turns VALUES (?,?,?,?,?,?)",
                    (message, node, scope, "{}", 0, json.dumps(result)),
                )
                return result
            expected = {}
            try:
                # Turns append a row before dispatch and keep it after completion. A
                # competing turn on this node may already have changed and settled it.
                if existing or node_version() != version:
                    before = initial_values()
                if before is None:
                    raise ValueError("Initial node observation unavailable")
                current = before[wire]
                result[before_field] = current
                held = check_before(current)
                if held:
                    result["status"] = held
                elif current == goal:
                    result.update(status="already_at_state")
                    result[after_field] = current
                else:
                    expected = {**before, wire: goal}
                    result.update(status="pending_reconciliation", executed=None, gateway_ack=None)
            except READ_ERRORS:
                result["status"] = "observation_failed"
            db.execute(
                "INSERT INTO contact_turns VALUES (?,?,?,?,?,?)",
                (message, node, scope, json.dumps(expected), int(bool(expected)), json.dumps(result)),
            )
        if not expected:
            return result

        # The reservation survives a process crash. Only its creator can dispatch; replays only observe.
        with db:
            db.execute("BEGIN IMMEDIATE")
            pending, cached = db.execute(
                "SELECT pending,receipt FROM contact_turns WHERE message=?", (message,)
            ).fetchone()
            if not pending:
                return json.loads(cached)
            # Obtain the slot before the final recheck so a queued command
            # never waits for capacity between grant validation and send.
            with _NODE_IO:
                try:
                    endpoint = connect(binding)
                    current_contacts = read_values(endpoint, binding)
                    if not verify_grant():
                        result.update(status="approval_expired", executed=False)
                    elif current_contacts != before:
                        result.update(status="state_changed", executed=False)
                except PermissionError:
                    result.update(status="approval_expired", executed=False)
                except READ_ERRORS:
                    result.update(status="verification_failed", executed=False)
                if result["status"] == "pending_reconciliation":
                    dispatched_ms = round(time.time() * 1000)
                    ack_ms = None
                    try:
                        result["gateway_ack"] = send(endpoint, binding["node_id"], wire, goal)
                        if result["gateway_ack"] is True:
                            ack_ms = round(time.time() * 1000)
                    except READ_ERRORS:
                        pass
                    readback_start = time.monotonic()
            if result["status"] == "pending_reconciliation":
                db.execute("INSERT INTO node_write_timing(message, dispatch_unix_ms, ack_unix_ms) VALUES (?,?,?)",
                           (message, dispatched_ms, ack_ms))
            finish()

        if result["status"] != "pending_reconciliation":
            return result

        def poll():
            nonlocal result
            reading = sample(endpoint)
            with db:
                db.execute("BEGIN IMMEDIATE")
                pending, cached = db.execute(
                    "SELECT pending,receipt FROM contact_turns WHERE message=?", (message,)
                ).fetchone()
                result = json.loads(cached)
                # A replay or the next command may have confirmed the old state
                # and moved the device again while this caller was waiting.
                if pending:
                    record_readback(reading, expected)
                    finish()

        # Make the ACK durable before polling. Other devices can use the
        # ledger while this node remains individually reserved for readback.
        offsets = READBACK_OFFSETS_SECONDS if property_turn or result.get("gateway_ack") is True else (0,)
        for offset in offsets:
            if offset:
                delay = readback_start + offset - time.monotonic()
                if delay <= 0:
                    continue
                time.sleep(delay)
            try:
                poll()
            except (TimeoutError, ConnectionError):
                continue
            except DomainError as error:
                if error.code in ("gateway_timeout", "gateway_connection_closed"):
                    continue
                break
            except READ_ERRORS:
                break
            if result["status"] != "pending_reconciliation":
                break
        return result
