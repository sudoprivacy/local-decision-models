"""Execute a bound absolute curtain position on the site's authenticated control service."""

import hashlib
import http.client
import json
import os
import re
import sqlite3
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path

from site_lamp_status import registered_reader

from ldm.contracts import DomainError
from ldm.site_approval import approval_active
from ldm.yeelight import exchange


# A moving or offline curtain can return immediately while one read-only vote finishes.
# When the worker is busy, another request scores synchronously after reading its motor.
_scene_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="curtain-scene")
_scene_slot = threading.BoundedSemaphore(1)


@contextmanager
def scene_selection(select):
    if select is None or not _scene_slot.acquire(blocking=False):
        yield select
        return
    try:
        vote = _scene_worker.submit(select)
    except RuntimeError:
        _scene_slot.release()
        yield select
        return
    vote.add_done_callback(lambda _: _scene_slot.release())
    try:
        yield vote.result
    finally:
        vote.cancel()


def percent(value):
    return type(value) is int and 0 <= value <= 100


def curtain_policy_path(config):
    folder = Path(os.environ["PROGRAMDATA"]) / "LocalDecisionModels/curtain"
    if "curtain_registration" not in config:
        return folder / "policy.private.json"
    parent = config["curtain_registration"]
    if not isinstance(parent, str) or not re.fullmatch("[0-9a-f]{64}", parent) or parent != config.get("approval_digest"):
        raise ValueError("Curtain registration must identify the approved room")
    return folder / f"room-{parent}.private.json"


def curtain_policy(config):
    path = curtain_policy_path(config)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != config["curtain_policy_sha256"]:
        raise PermissionError("Curtain enrollment changed")
    return validate_curtain_policy(config, json.loads(raw))


def validate_curtain_policy(config, doc):
    if "curtain_registration" in config:
        active = (config.get("grant_lifetime") == "until_revoked" and approval_active(config)
                  and doc.get("parent_approval_sha256") == config["curtain_registration"] == config["approval_digest"]
                  and "expires_at" in doc and doc["expires_at"] is None)
    else:
        active = (type(doc.get("expires_at")) in (int, float) and type(config.get("expires_at")) in (int, float)
                  and time.time() < min(doc["expires_at"], config["expires_at"]))
    if (
        doc.get("actor") != config["actor"]
        or doc.get("thread") != config["thread"]
        or doc.get("product_type") != 6
        or doc.get("property") != "tp"
        or doc.get("physical_target_confirmed") is not True
        or doc.get("manual_control") not in ("app", "wall", "motor")
        or not isinstance(doc.get("gateway_identity"), str)
        or not doc["gateway_identity"]
        or type(doc.get("node_id")) is not int
        or not 0 < doc["node_id"] < 2**64
        or type(doc.get("room_id")) is not int
        or doc["room_id"] < 0
        or not active
        or not isinstance(doc.get("positions"), list)
        or not 1 <= len(doc["positions"]) <= 101
        or not all(percent(value) for value in doc["positions"])
    ):
        raise PermissionError("Curtain action outside site policy")
    for key in ("owner_token", "web_key", "model_key"):
        digest = hashlib.sha256(Path(config[key + "_file"]).read_bytes().strip()).hexdigest()
        if digest != doc.get(key + "_sha256"):
            raise PermissionError("Credential outside curtain enrollment")
    if "curtain_web_score_key_file" in config:
        raw = Path(config["curtain_web_score_key_file"]).read_bytes().strip()
        if hashlib.sha256(raw).hexdigest() != doc.get("web_score_key_sha256"):
            raise PermissionError("Web scoring identity outside curtain enrollment")
    return doc


def observation(reader, node_id):
    rows = reader.query("gateway_get.node", node_id)
    if len(rows) != 1:
        raise ValueError("Missing or ambiguous curtain")
    row = rows[0]
    values = row.get("params")
    if (
        row.get("id") != node_id
        or row.get("nt", 2) != 2
        or row.get("pt") != 6
        or row.get("o") is not True
        or not isinstance(values, dict)
        or type(values.get("rs")) is not int
        or values["rs"] != 1
        or not all(percent(values.get(k)) for k in ("cp", "tp"))
    ):
        raise ValueError("Missing calibrated online curtain state")
    return {"online": True, "calibrated": True, "position": values["cp"], "target": values["tp"]}


def set_position(reader, node, goal):
    response = exchange(
        reader.host,
        reader.port,
        {
            "id": 2,
            "method": "gateway_set.prop",
            "nodes": [{"id": node, "nt": 2, "set": {"tp": goal}}],
        },
        reader.timeout,
    )
    return response.get("result") == "ok"


def reconcile_stopped_curtain(db, target, read_position):
    """Close a completed observation window when a fresh motor reading confirms it stopped elsewhere."""
    row = db.execute(
        "SELECT message,requested,receipt FROM curtain_turns WHERE target=? AND pending=1", (target,)
    ).fetchone()
    if row is None:
        return
    message, requested, raw = row
    receipt = json.loads(raw)
    observed = receipt.get("position_after")
    # The final pair is stored only after the first request has finished polling.
    if (receipt.get("gateway_ack") is not True or not percent(observed) or observed == requested
            or receipt.get("target_after") != observed or receipt.get("status") != "pending_reconciliation"):
        return
    try:
        now = read_position()
    except (DomainError, OSError, ValueError, TypeError, KeyError, IndexError, http.client.HTTPException):
        return
    if now["position"] != observed or now["target"] != observed:
        return
    receipt.update(status="position_not_reached", executed=None, confirmed_stopped_at=observed)
    with db:
        db.execute(
            """UPDATE curtain_turns SET receipt=?,pending=0
               WHERE target=? AND message=? AND pending=1 AND receipt=?""",
            (json.dumps(receipt), target, message, raw),
        )


def curtain_turn(
    config,
    request,
    score,
    still_enrolled,
    *,
    policy=curtain_policy,
    connect=registered_reader,
    send=set_position,
    settle_seconds=25,
    signed_goal=None,
    raw_request=False,
    source_scope=None,
    select_scene=None,
):
    if (
        not isinstance(request, dict)
        or set(request) != {"actor", "thread", "message", "text"}
        or any(request[k] != config[k] for k in ("actor", "thread"))
        or not isinstance(request["message"], str)
        or not 0 < len(request["message"]) <= 200
        or not isinstance(request["text"], str)
        or not request["text"].strip() or len(request["text"]) > (512 if raw_request else 256)
    ):
        raise PermissionError("Request outside curtain grant")
    digest = hashlib.sha256(request["text"].encode()).hexdigest() if raw_request else None
    if source_scope is not None:
        digest = hashlib.sha256(json.dumps([request["text"], source_scope], sort_keys=True).encode()).hexdigest()
    if raw_request and signed_goal is None:
        goal = None
    elif signed_goal is None:
        match = re.fullmatch(
            r"(?:请)?(?:把|将)?办公室(?:的)?窗帘(?:的)?(?:目标位置|位置)?(?:设置到|设置为|设为|设到|调到|调至|移到)([0-9]{1,3})[%％][。！]?",
            request["text"].strip(),
        )
        if not match:
            raise PermissionError("Request must specify an absolute curtain position")
        goal = int(match[1])
    elif percent(signed_goal):
        goal = signed_goal
    else:
        raise PermissionError("Invalid signed absolute curtain position")
    expected_goal = goal
    grant = policy(config)
    if not still_enrolled() or (goal is not None and goal not in grant["positions"]):
        raise PermissionError("Position outside current grant")
    target = json.dumps([grant["gateway_identity"], grant["room_id"], grant["node_id"]])
    message = json.dumps([request["actor"], request["thread"], request["message"]])
    node = grant["node_id"]
    result = {
        "environment": config["environment"],
        "message": request["message"],
        "requested_position": goal,
        "executed": False,
    }
    errors = (DomainError, OSError, ValueError, TypeError, KeyError, IndexError, http.client.HTTPException)

    def reader():
        return connect({**grant, "interface": config.get("interface")})

    with closing(sqlite3.connect(config["ledger"], timeout=5)) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS curtain_turns (
            target TEXT, message TEXT, requested INTEGER, receipt TEXT NOT NULL, pending INTEGER NOT NULL,
            PRIMARY KEY(target,message))""")
        db.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS curtain_pending ON curtain_turns(target) WHERE pending=1"
        )

        reconcile_stopped_curtain(db, target, lambda: observation(reader(), node))

        def save():
            db.execute(
                """INSERT INTO curtain_turns VALUES (?,?,?,?,?)
                ON CONFLICT(target,message) DO UPDATE SET receipt=excluded.receipt,pending=excluded.pending""",
                (
                    target,
                    message,
                    goal,
                    json.dumps({**result, "_source_digest": digest} if raw_request else result),
                    int(result["status"] == "pending_reconciliation"),
                ),
            )

        def previous():
            row = db.execute(
                "SELECT requested,receipt FROM curtain_turns WHERE target=? AND message=?",
                (target, message),
            ).fetchone()
            if row:
                saved = json.loads(row[1])
                if saved.pop("_source_digest", None) != digest or (expected_goal is not None and row[0] != expected_goal):
                    raise PermissionError("Message reused for another position or request")
                return saved
            if db.execute("SELECT 1 FROM curtain_turns WHERE target=? AND pending=1", (target,)).fetchone():
                return {**result, "status": "previous_turn_unresolved"}
            return None

        with db:
            db.execute("BEGIN IMMEDIATE")
            cached = previous()
        if cached is not None:
            if cached["status"] == "pending_reconciliation":
                goal = cached["requested_position"]
                # Only reconcile an uncertain send. A duplicate must never transmit again.
                try:
                    now = observation(reader(), node)
                except errors:
                    return cached
                if now["position"] == now["target"] == goal:
                    with db:
                        db.execute("BEGIN IMMEDIATE")
                        result = previous()
                        if result["status"] == "pending_reconciliation":
                            # Older receipts have no dispatch clock. Record only events we saw.
                            result.setdefault("motor_unix_ms", {})["arrival_observed"] = round(time.time() * 1000)
                            result.update(
                                status="position_observed",
                                executed=True if result["gateway_ack"] else None,
                                position_after=goal,
                                target_after=goal,
                            )
                            save()
                        return result
            return cached
        phase = "observation_failed"
        try:
            scene_ms = 0
            with scene_selection(select_scene) as selected:
                before = observation(reader(), node)
                result["position_before"] = before["position"]
                if selected is not None and before["position"] == before["target"]:
                    phase = "scoring_failed"
                    scene_ms = selected()
            if before["position"] != before["target"]:
                result["status"] = "in_motion"
            else:
                phase = "scoring_failed"
                advice = score(config, request["text"], "residential.curtain.observation.v1", before)
                if not percent(advice["position_before"]) or advice["position_before"] != before["position"]:
                    raise ValueError("Model observation mismatch")
                result.update(model_action=advice["model_action"], model_ms=scene_ms + advice["inference_ms"])
                if raw_request and signed_goal is None:
                    if advice["model_action"] == "keep":
                        goal = before["position"]
                    elif advice["model_action"] == "set_position" and percent(advice["proposed_position"]):
                        goal = advice["proposed_position"]
                    result["requested_position"] = goal
                if goal == before["position"] and advice["model_action"] == "keep":
                    result.update(status="already_at_position", position_after=goal)
                elif (
                    advice["model_action"] != "set_position"
                    or not percent(advice["proposed_position"])
                    or advice["proposed_position"] != goal
                    or goal == before["position"]
                ):
                    result["status"] = "action_held"
        except errors:
            result["status"] = phase
        if goal is not None and goal not in grant["positions"]:
            raise PermissionError("Position outside current grant")

        with db:
            db.execute("BEGIN IMMEDIATE")
            cached = previous()
            if cached is not None:
                return cached
            if "status" not in result:
                # No intervening model or network work between the last identity/state check and reservation.
                try:
                    endpoint = reader()
                    if observation(endpoint, node) != before:
                        result["status"] = "state_changed"
                except errors:
                    result["status"] = "observation_failed"
            if "status" not in result:
                if not still_enrolled() or policy(config) != grant:
                    raise PermissionError("Curtain enrollment revoked")
                result.update(status="pending_reconciliation", executed=None, gateway_ack=None)
            save()
        if result["executed"] is not None:
            return result

        with db:
            db.execute("BEGIN IMMEDIATE")
            cached = previous()
            if cached["status"] != "pending_reconciliation":
                return cached
            try:
                authorized = still_enrolled() and policy(config) == grant
            except (PermissionError, FileNotFoundError):
                authorized = False
            if not authorized:
                result.update(status="approval_expired", executed=False)
                save()
                return result
            dispatched = time.monotonic()
            timing = {}
            result["motor_timing_ms"] = timing
            wall = {"dispatch": round(time.time() * 1000)}
            result["motor_unix_ms"] = wall
            try:
                result["gateway_ack"] = send(endpoint, node, goal)
                if result["gateway_ack"] is True:
                    wall["gateway_ack"] = round(time.time() * 1000)
                    timing["gateway_ack"] = round((time.monotonic() - dispatched) * 1000)
            except errors:
                pass  # The gateway may have accepted a write even if its response was lost.
            save()
        poll_started = time.monotonic()
        deadline = poll_started + settle_seconds
        next_regular = None
        while True:
            try:
                now = observation(endpoint, node)
                elapsed_ms = round((time.monotonic() - dispatched) * 1000)
                result.update(position_after=now["position"], target_after=now["target"])
                # An echoed destination can precede the first changed position by seconds.
                if now["target"] == goal:
                    timing.setdefault("first_target_report", elapsed_ms)
                if now["position"] != before["position"]:
                    timing.setdefault("first_position_change", elapsed_ms)
                if now["position"] == now["target"] == goal:
                    wall["arrival_observed"] = round(time.time() * 1000)
                    timing["arrival_observed"] = elapsed_ms
                    result.update(
                        status="position_observed", executed=True if result["gateway_ack"] else None
                    )
                    break
            except errors:
                pass
            sampled = time.monotonic()
            left = deadline - sampled
            if left <= 0:
                break
            if next_regular is not None and sampled < next_regular:
                # The extra read must not push back the existing half-second check.
                next_poll = next_regular
                next_regular = None
            else:
                next_poll = sampled + 0.5
                next_regular = None
                if sampled - poll_started < 2:
                    next_regular = next_poll
                    next_poll = sampled + 0.25
            time.sleep(min(next_poll - sampled, left))
        with db:
            db.execute("BEGIN IMMEDIATE")
            cached = previous()
            if cached["status"] == "position_observed":
                return cached
            save()
        return result
