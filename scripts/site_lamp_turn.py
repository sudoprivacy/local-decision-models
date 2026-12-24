"""Loopback bridge for one operator-approved MossWork turn on a bound office lamp."""

import argparse
import hashlib
import hmac
import http.client
import json
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, closing
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from site_lamp_status import registered_reader

from ldm.contracts import DomainError
from ldm.site_approval import approval_active

REQUESTS = {"打开办公室演示灯", "打开办公室的演示灯"}
RESTORE_REQUEST = "恢复办公室演示灯"
MODEL = "home-decision-9b"
sys.path.append(str(Path(__file__).resolve().parents[1] / "plugins" / "office-lamp"))


def model_decision(config, text, schema, observation):
    dest = urlsplit(config["model_origin"])
    local = dest.scheme == "http" and dest.hostname in ("127.0.0.1", "localhost", "::1")
    if (
        (not local and dest.scheme != "https")
        or dest.path not in ("", "/")
        or not dest.hostname
        or dest.username
        or dest.password
        or dest.query
        or dest.fragment
    ):
        raise ValueError("expected private HTTPS or forwarded loopback model origin")
    raw_key = Path(config["model_key_file"]).read_bytes().strip()
    if "model_key_sha256" in config and hashlib.sha256(raw_key).hexdigest() != config["model_key_sha256"]:
        raise ValueError("The active model credential differs from the approved endpoint registration")
    key = raw_key.decode("ascii")
    conn_type = http.client.HTTPConnection if local else http.client.HTTPSConnection
    conn = conn_type(dest.hostname, dest.port, timeout=100)
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": schema + "\n" + json.dumps(observation)},
            {"role": "user", "content": text},
        ],
    }
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(payload).encode(),
            {"Content-Type": "application/json", "Authorization": "Bearer " + key},
        )
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError("model unavailable")
        body = response.read(65537)
        if len(body) > 65536:
            raise ValueError("oversized model result")
        advice = json.loads(json.loads(body)["choices"][0]["message"]["content"])
    finally:
        conn.close()
    if advice.get("mode") != "advice" or advice.get("model") != MODEL or advice.get("executed") is not False:
        raise ValueError("invalid observation receipt")
    return advice


def model_advice(config, text, power):
    advice = model_decision(config, text, "residential.lamp.observation.v1", {"online": True, "power": power})
    if advice.get("power_before") is not power:
        raise ValueError("model returned a different lamp observation")
    return advice


class FieldProcessError(ValueError):
    def __init__(self, proc):
        super().__init__("site tool failed")
        self.exit_code = proc.returncode
        self.field_code = None
        if len(proc.stdout) <= 65536:
            try:
                failure = json.loads(proc.stdout)
            except (ValueError, UnicodeDecodeError):
                return
            code = failure.get("error_code") if isinstance(failure, dict) else None
            if isinstance(code, str) and re.fullmatch(r"lamp_[a-z_]{1,60}", code):
                self.field_code = code


def _insert_readback(db, row):
    db.execute("CREATE TABLE IF NOT EXISTS field_readbacks (trial TEXT, action TEXT, "
               "samples TEXT NOT NULL, PRIMARY KEY(trial,action))")
    db.execute("INSERT OR IGNORE INTO field_readbacks VALUES (?,?,?)", row)


def _save_readback(config, row):
    try:
        with closing(sqlite3.connect(config["ledger"], timeout=1)) as db, db:
            _insert_readback(db, row)
    except sqlite3.Error:
        pass  # Diagnostic storage never changes a field result or causes a resend.


def device(config, *args, run_command=None, preflight_ms=None, records=None):
    if run_command is None:
        run_command = subprocess.run
    secret = Path(config["owner_token_file"]).read_bytes().strip()
    proc = run_command([*config["lamp_cli"], *args], input=secret + b"\n", capture_output=True, timeout=45)
    if proc.returncode not in (0, 2):
        raise FieldProcessError(proc)
    if len(proc.stdout) > 65536:
        raise ValueError("oversized field receipt")
    receipt = json.loads(proc.stdout)
    if not isinstance(receipt, dict):
        raise ValueError("invalid field receipt")
    trial = receipt.get("trial_id")
    confirmed = len(args) == 3 and args[0] in ("apply", "restore") and args[1:] == ("--confirm", trial)
    absolute = (len(args) == 5 and args[0] == "set-power" and isinstance(trial, str)
                and re.fullmatch("[0-9a-f]{32}", trial) is not None)
    if (absolute or confirmed) and proc.stderr:
        # Store the field wrapper's restricted projection in the private site ledger.
        # Keep stderr and detailed physical samples out of the employee/model response.
        tail = proc.stderr.rstrip().split(b"\n")[-1]
        if tail.startswith(b"LDM_LAMP_TRACE ") and len(tail) <= 8192:
            try:
                samples = json.loads(tail.removeprefix(b"LDM_LAMP_TRACE "))
                # Only a signed baseline can add four bounded midpoints and three late checks.
                signed = (absolute and isinstance(samples, list) and samples and isinstance(samples[0], dict)
                          and samples[0].get("event") == "signed_baseline")
                limit = 26 if absolute else 25
                if signed and 26 < len(samples) <= 33:
                    slots = {r["late_slot_ms"] for r in samples[3:] if isinstance(r, dict)
                             and type(r.get("late_slot_ms")) is int
                             and r["late_slot_ms"] in (1125, 1375, 1625, 2375, 2625, 2875, 3125)}
                    limit += len(slots)
                if isinstance(samples, list) and 0 < len(samples) <= limit:
                    if (absolute and isinstance(samples[0], dict) and samples[0].get("event") == "read"
                            and isinstance(preflight_ms, dict)
                            and preflight_ms.keys() == {"names", "probe", "both", "to_worker"}
                            and all(type(v) is int and 0 <= v <= 60_000 for v in preflight_ms.values())
                            and max(preflight_ms["names"], preflight_ms["probe"]) <= preflight_ms["both"]):
                        # The first two spans overlap. All four are diagnostics only.
                        samples[0]["preflight_ms"] = preflight_ms
                    elif (absolute and isinstance(samples[0], dict) and samples[0].get("event") in ("read", "signed_baseline")
                          and isinstance(preflight_ms, dict)
                          and preflight_ms.keys() == {"prepared_identity", "both", "to_worker"}
                          and preflight_ms["prepared_identity"] is True
                          and all(type(preflight_ms[k]) is int and 0 <= preflight_ms[k] <= 60_000
                                  for k in ("both", "to_worker"))):
                        samples[0]["prepared_identity_ms"] = {k: preflight_ms[k] for k in ("both", "to_worker")}
                    row = trial, args[0], json.dumps(samples)
                    if absolute and records is not None:
                        records.readback = row
                    else:
                        _save_readback(config, row)
            except ValueError:
                pass
    if proc.returncode == 2 and not (args[0] in ("apply", "restore") and receipt.get("status") == "manual_recovery"):
        raise ValueError("site tool did not finish the requested operation")
    return receipt


def write_outcome(receipt, trial, *, opening):
    """Only attribute an ACK to the confirmed attempt in this cycle."""
    if not isinstance(receipt, dict):
        raise ValueError("invalid field receipt")
    expected = "applied" if opening else "restored"
    attempts = receipt.get("write_attempts_upper_bound")
    ack = receipt.get("last_write_acknowledged")
    if (
        receipt.get("trial_id") != trial or receipt.get("requested_power") != "on"
        or receipt.get("restore_power") != "off" or type(attempts) is not int
        or attempts != (1 if opening else 2) or type(ack) is not bool
        or receipt.get("status") not in (expected, "manual_recovery")
    ):
        raise ValueError("uncorrelated field receipt")
    if receipt["status"] == "manual_recovery":
        outcome = {"status": "pending_reconciliation", "executed": None, "gateway_ack": ack}
        if receipt.get("last_error_code") == "lamp_readback_mismatch":
            outcome["readback_matched"] = False
        return outcome
    return {"status": expected, "executed": True if ack else None, "gateway_ack": ack, "power_after": opening}


def create_recovery_table(db):
    db.execute("CREATE TABLE IF NOT EXISTS verified_recoveries (cycle TEXT PRIMARY KEY, "
               "trial_id TEXT NOT NULL, verified_at REAL NOT NULL)")


def reconcile_closed_open(config, call_device=device, *, close_expired=False):
    """Record independent field closure without changing the original web receipt."""
    if config.get("grant_mode") != "repeatable":
        raise ValueError("Requires an installed repeatable grant")
    with closing(sqlite3.connect(config["ledger"], timeout=5)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute(
            "SELECT m.cycle,p.trial_id,t.receipt,m.message,r.receipt FROM grant_messages m "
            "LEFT JOIN prepared p ON p.grant_id=m.cycle LEFT JOIN trials t ON t.grant_id=m.cycle "
            "LEFT JOIN restorations r ON r.grant_id=m.cycle "
            "WHERE m.enrollment=? AND m.kind='open' AND m.refusal IS NULL ORDER BY m.rowid DESC LIMIT 1",
            (config["grant"],),
        ).fetchone()
        if not row or not row[1] or not row[2]:
            raise ValueError("Missing correlated open receipt")
        cycle, trial, raw, open_message, restoration = row
        receipt = json.loads(raw)
        restore = json.loads(restoration) if restoration else {}
        uncertain_open = receipt.get("status") == "pending_reconciliation" and receipt.get("readback_matched") is False
        uncertain_restore = (receipt.get("status") == "applied" and receipt.get("power_after") is True
                             and receipt.get("restore_ref") == open_message and restore.get("status") == "pending_reconciliation"
                             and "executed" in restore and restore["executed"] is None)
        expired_open = (close_expired and restoration is None and receipt.get("status") == "applied"
                        and receipt.get("power_after") is True and receipt.get("restore_ref") == open_message)
        if (receipt.get("power_before") is not False or receipt.get("gateway_ack") is not True
                or not (uncertain_open or uncertain_restore or expired_open)):
            raise ValueError("No matching acknowledged open mismatch or unresolved restoration")
        field = call_device(config, "status")
        if field.get("trial_id") != trial:
            from site_field_process import NAMED_LAMP_RELEASE

            cli = config.get("lamp_cli", [])
            if len(cli) >= 5 and cli[4] == NAMED_LAMP_RELEASE:
                # Newer field operations can hide a genuine older closure from "status".
                # Only a terminal receipt for this exact trial and physical target is eligible.
                historical = call_device(config, "historical-status", trial)
                if historical.get("status") == "manual_closed":
                    field = historical
        if expired_open and field.get("status") == "applied":
            expires = field.get("confirmation_expires_at_unix")
            if (field.get("trial_id") != trial or type(expires) not in (float, int)
                    or not 0 < expires <= time.time() or field.get("requested_power") != "on"
                    or field.get("restore_power") != "off" or field.get("last_write_acknowledged") is not True
                    or type(field.get("write_attempts_upper_bound")) is not int
                    or field["write_attempts_upper_bound"] != 1):
                raise ValueError("Field open is not the same expired acknowledged trial")
            # The native manual-close reads the full original state and sends no device command.
            call_device(config, "manual-close", "--confirm", trial)
            field = call_device(config, "status")
        attempts = field.get("write_attempts_upper_bound")
        ack = field.get("last_write_acknowledged")
        if not (field.get("trial_id") == trial and field.get("status") == "manual_closed"
                and field.get("requested_power") == "on" and field.get("restore_power") == "off"
                and type(attempts) is int and type(ack) is bool):
            raise ValueError("The same field operation has no verified closure")
        # At one attempt the ACK must be the original open. At two it belongs
        # to the restore and must agree with any ACK the web service recorded.
        if attempts == 1:
            matches = ack and "gateway_ack" not in restore
        else:
            matches = attempts == 2 and uncertain_restore and ("gateway_ack" not in restore or restore["gateway_ack"] is ack)
        if not matches:
            raise ValueError("The same field operation has no verified closure")
        create_recovery_table(db)
        db.execute("INSERT OR IGNORE INTO verified_recoveries VALUES (?,?,?)", (cycle, trial, time.time()))
    return {"status": "independent_recovery_verified", "device_commands_sent": 0}


def create_supersession_table(db):
    db.execute("CREATE TABLE IF NOT EXISTS absolute_closures (trial TEXT PRIMARY KEY, message TEXT NOT NULL)")


def _retain_turn_wal(resources, config, registration, stop_directory):
    """Keep the installed WAL open between commits, with no transaction or shared writer."""
    local = os.environ.get("LOCALAPPDATA")
    if not local or config.get("environment") != "office" or not config.get("ledger"):
        return None
    root = Path(local) / "LocalDecisionModels" / "OfficeGateway"
    path = root / "turns.sqlite"
    if (not root.is_absolute() or registration != root / "turn.json" or stop_directory != root
            or Path(config["ledger"]) != path):
        return None
    try:
        if path.resolve(strict=True) != path or not path.is_file():
            return None
        if sys.platform == "win32":
            import ctypes

            if ctypes.windll.kernel32.GetDriveTypeW(path.anchor) != 3:
                return None
        # mode=rw never creates a missing file, and permits SQLite to clean up
        # its WAL on last close. Request threads keep their own FULL commits.
        with ExitStack() as pending:
            db = pending.enter_context(closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=0)))
            db.execute("PRAGMA query_only=ON")
            if (db.execute("PRAGMA journal_mode").fetchone() != ("wal",)
                    or db.execute("PRAGMA synchronous").fetchone() != (2,)
                    or db.execute("PRAGMA query_only").fetchone() != (1,)):
                return None
            db.execute("SELECT count(*) FROM sqlite_schema").fetchone()
            if db.in_transaction:
                return None
            resources.enter_context(pending.pop_all())
            return db
    except (sqlite3.Error, OSError, RuntimeError, ValueError):
        # A missing, busy or incompatible ledger retains per-operation open/close.
        return None


class PowerRecords:
    """One synchronous site commit after native persistence, before the HTTP result."""

    def __init__(self, config):
        self.config = config
        self.closures = []
        self.readback = None

    def _insert_closures(self, db):
        create_supersession_table(db)
        db.executemany("INSERT OR IGNORE INTO absolute_closures VALUES (?,?)", self.closures)

    def save(self):
        if not self.closures:
            if self.readback is not None:
                _save_readback(self.config, self.readback)
            return
        adding_trace = False
        try:
            with closing(sqlite3.connect(self.config["ledger"], timeout=5)) as db, db:
                self._insert_closures(db)
                if self.readback is not None:
                    adding_trace = True
                    _insert_readback(db, self.readback)
        except sqlite3.Error:
            if not adding_trace:
                if self.readback is not None:
                    _save_readback(self.config, self.readback)
                raise
            # An optional trace can fail or roll back the transaction. Persist
            # required closures alone. Never invoke or retry the device here.
            with closing(sqlite3.connect(self.config["ledger"], timeout=5)) as db, db:
                self._insert_closures(db)


def reserve_repeatable(db, config, message, opening, restore_for):
    """Bind this message to exactly one open/restore cycle, including rejected requests."""
    kind = "open" if opening else "restore"
    enrollment = config["grant"]
    target = config.get("target")
    if config["environment"] == "office" and (not isinstance(target, dict) or not target):
        raise PermissionError("missing installed target binding")
    binding = json.dumps([config["environment"], config["actor"], config["thread"], target], sort_keys=True)
    with db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE IF NOT EXISTS repeatable_grants (id TEXT PRIMARY KEY, binding TEXT NOT NULL)"
        )
        db.execute("INSERT OR IGNORE INTO repeatable_grants VALUES (?,?)", (enrollment, binding))
        if (
            db.execute("SELECT binding FROM repeatable_grants WHERE id=?", (enrollment,)).fetchone()[0]
            != binding
        ):
            raise PermissionError("registered grant scope differs")
        db.execute(
            "CREATE TABLE IF NOT EXISTS grant_messages (enrollment TEXT, message TEXT, kind TEXT, "
            "restore_for TEXT, cycle TEXT, refusal TEXT, PRIMARY KEY(enrollment,message))"
        )
        db.execute(
            "CREATE INDEX IF NOT EXISTS grant_opens ON grant_messages(enrollment,kind) WHERE refusal IS NULL"
        )
        row = db.execute(
            "SELECT kind,restore_for,cycle,refusal FROM grant_messages WHERE enrollment=? AND message=?",
            (enrollment, message),
        ).fetchone()
        if row:
            if (kind, restore_for) != row[:2]:
                raise PermissionError("message reused for a different operation")
            return row[2], row[3]
        if db.execute("SELECT 1 FROM trials WHERE grant_id=?", (enrollment,)).fetchone():
            raise PermissionError("register a separate repeatable grant")
        create_recovery_table(db)
        create_supersession_table(db)
        latest = db.execute(
            "SELECT m.message,m.cycle,t.receipt,r.receipt,COALESCE(v.trial_id,a.trial) FROM grant_messages m "
            "LEFT JOIN trials t ON t.grant_id=m.cycle LEFT JOIN restorations r ON r.grant_id=m.cycle "
            "LEFT JOIN verified_recoveries v ON v.cycle=m.cycle "
            "LEFT JOIN prepared p ON p.grant_id=m.cycle LEFT JOIN absolute_closures a ON a.trial=p.trial_id "
            "WHERE m.enrollment=? AND m.kind='open' AND m.refusal IS NULL ORDER BY m.rowid DESC LIMIT 1",
            (enrollment,),
        ).fetchone()
        cycle = refusal = None
        if opening:
            if latest:
                state = json.loads(latest[2])["status"] if latest[2] else "pending_reconciliation"
                restored = latest[3] and json.loads(latest[3])["status"] == "restored"
                if state == "pending_reconciliation" and latest[4] is None:
                    refusal = "pending_reconciliation"
                elif state == "applied" and not restored and latest[4] is None:
                    refusal = "restore_required"
            if not refusal:
                cycle = "cycle-" + uuid.uuid4().hex
        elif (
            latest and restore_for == latest[0] and latest[2] and latest[4] is None
            and json.loads(latest[2])["status"] == "applied"
        ):
            cycle = latest[1]
        else:
            refusal = "restore_unmatched"
        db.execute(
            "INSERT INTO grant_messages VALUES (?,?,?,?,?,?)",
            (enrollment, message, kind, restore_for, cycle, refusal),
        )
        return cycle, refusal


def stored_receipt(raw):
    if not raw:
        return {"status": "pending_reconciliation"}
    receipt = json.loads(raw)
    # Earlier versions marked readback as execution even when the gateway ACK was lost.
    if receipt.get("status") in ("applied", "restored") and receipt.get("gateway_ack") is not True:
        receipt["executed"] = None
    return receipt


def restore_turn(config, db, message, call_device):
    grant = config["grant"]
    with db:
        db.execute("BEGIN IMMEDIATE")
        previous = db.execute("SELECT receipt FROM restorations WHERE grant_id=?", (grant,)).fetchone()
        if previous:
            return stored_receipt(previous[0])
        if not approval_active(config):
            raise PermissionError("approval expired")
        applied = db.execute(
            "SELECT t.receipt, p.trial_id FROM trials t JOIN prepared p USING(grant_id) WHERE t.grant_id=?",
            (grant,),
        ).fetchone()
        if not applied or not applied[0] or json.loads(applied[0]).get("status") != "applied":
            raise PermissionError("no confirmed change to restore")
        trial = applied[1]
        db.execute("INSERT INTO restorations VALUES (?,?,NULL)", (grant, message))
    result = {"environment": config["environment"], "status": "pending_reconciliation", "executed": None}
    if config["environment"] == "fixture":
        result["physical_commands_sent"] = 0
    try:
        receipt = call_device(config, "restore", "--confirm", trial)
        result.update(write_outcome(receipt, trial, opening=False))
    except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired, http.client.HTTPException):
        pass  # Keep the durable reservation for reconciliation after any uncertain outcome.
    with db:
        db.execute("UPDATE restorations SET receipt=? WHERE grant_id=?", (json.dumps(result), grant))
    return result


def run_turn(config, request, call_device=device, score=model_advice, still_enrolled=None):
    if (
        not isinstance(request, dict)
        or request.get("actor") != config["actor"]
        or request.get("thread") != config["thread"]
    ):
        raise PermissionError("actor or conversation outside grant")
    text = request.get("text")
    employee_text = request.get("employee_text", text)
    if not isinstance(employee_text, str) or not 1 <= len(employee_text.strip()) <= 512:
        raise PermissionError("missing original employee request")
    turn = request.get("message")
    if (
        not isinstance(text, str)
        or (text not in REQUESTS and text != RESTORE_REQUEST)
        or not isinstance(turn, str)
        or not 0 < len(turn) <= 200
    ):
        raise PermissionError("request outside grant")
    grant = config["grant"]
    # Commit the reservation before prepare. A crash or lost HTTP response cannot replay apply.
    db = sqlite3.connect(config["ledger"], timeout=5)
    try:
        with db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS trials (grant_id TEXT PRIMARY KEY, message TEXT NOT NULL, receipt TEXT)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS prepared (grant_id TEXT PRIMARY KEY, trial_id TEXT NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS restorations (grant_id TEXT PRIMARY KEY, message TEXT, receipt TEXT)"
            )
        mode = config.get("grant_mode", "single")
        if mode not in ("single", "repeatable"):
            raise PermissionError("unknown grant mode")
        if mode == "repeatable":
            if not approval_active(config):
                raise PermissionError("approval expired")
            ref = request.get("restore_for") if text == RESTORE_REQUEST else None
            if text == RESTORE_REQUEST and (not isinstance(ref, str) or not 0 < len(ref) <= 200):
                raise PermissionError("restore requires the matching open message")
            grant, refusal = reserve_repeatable(db, config, turn, text != RESTORE_REQUEST, ref)
            if refusal:
                return {"environment": config["environment"], "status": refusal, "executed": False}
            config = {**config, "grant": grant}
        if text == RESTORE_REQUEST:
            if still_enrolled is not None and not still_enrolled():
                raise PermissionError("enrollment revoked")
            return restore_turn(config, db, turn, call_device)
        with db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute("SELECT message,receipt FROM trials WHERE grant_id=?", (grant,)).fetchone()
            if previous:
                if previous[0] != turn:
                    raise PermissionError("single-use approval already reserved")
                return stored_receipt(previous[1])
            if not approval_active(config):
                raise PermissionError("approval expired")
            db.execute("INSERT INTO trials VALUES (?,?,NULL)", (grant, turn))
        start = time.perf_counter()
        result = {"environment": config["environment"], "status": "observation_failed", "executed": False}
        if config["environment"] == "fixture":
            result["physical_commands_sent"] = 0
        phase = "prepare"
        try:
            observation = call_device(config, "prepare", "on")
            status = observation["status"]
            power = observation["restore_power"] == "on"
            trial = observation["trial_id"]
            expiry = observation["confirmation_expires_at_unix"]
            if (
                not isinstance(trial, str)
                or not trial
                or observation["requested_power"] != "on"
                or observation["restore_power"] not in ("on", "off")
                or status != ("no_change" if power else "prepared")
                or observation["write_attempts_upper_bound"] != 0
            ):
                raise ValueError("unverified preparation")
            with db:
                db.execute("INSERT INTO prepared VALUES (?,?)", (grant, trial))
            phase = "score"
            result.update(
                power_before=power,
                observation_source="gateway_query",
                device_reported_at=None,
                prepare_ms=round((time.perf_counter() - start) * 1000),
            )
            scoring = time.perf_counter()
            advice = score(config, employee_text, power)
            action = advice["model_action"]
            result.update(
                model_action=action,
                model_ms=advice["inference_ms"],
                model_roundtrip_ms=round((time.perf_counter() - scoring) * 1000),
            )
            if power and action == "keep":
                result.update(status="already_on", power_after=True)
            elif power or action != "turn_on":
                result["status"] = "action_held"
            elif not time.time() < expiry or not approval_active(config) or (
                still_enrolled is not None and not still_enrolled()
            ):
                result["status"] = "approval_expired"
            else:
                phase = "apply"
                apply_started = time.perf_counter()
                applied = call_device(config, "apply", "--confirm", trial)
                result["apply_and_readback_ms"] = round((time.perf_counter() - apply_started) * 1000)
                result.update(write_outcome(applied, trial, opening=True))
                if result["status"] == "applied" and mode == "repeatable":
                    result["restore_ref"] = turn
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            subprocess.TimeoutExpired,
            http.client.HTTPException,
        ) as exc:
            if phase == "prepare":
                result["prepare_ms"] = round((time.perf_counter() - start) * 1000)
                # Operators can inspect the cause locally. Keep native output, paths and tokens out of the web reply.
                try:
                    db.execute("CREATE TABLE IF NOT EXISTS prepare_failures "
                               "(grant_id TEXT PRIMARY KEY, exception_type TEXT NOT NULL, exit_code INTEGER, field_code TEXT)")
                    db.execute("INSERT OR IGNORE INTO prepare_failures VALUES (?,?,?,?)",
                               (grant, type(exc).__name__, getattr(exc, "exit_code", None), getattr(exc, "field_code", None)))
                except sqlite3.Error:
                    pass  # A diagnostic failure must not alter the turn receipt or trigger another command.
            result["status"] = {
                "prepare": "observation_failed",
                "score": "scoring_failed",
                "apply": "pending_reconciliation",
            }[phase]
            if phase == "apply":
                result["executed"] = None
        result["site_ms"] = round((time.perf_counter() - start) * 1000)
        with db:
            db.execute("UPDATE trials SET receipt=? WHERE grant_id=?", (json.dumps(result), grant))
        return result
    finally:
        db.close()


def scored_lamp_turn(config, request, call_device, still_enrolled):
    from lamp_score_receipt import request_digest, verify

    key = config.get("web_score_key_file")
    if (
        not key or not isinstance(request, dict)
        or not isinstance(request.get("text"), str) or request["text"] not in REQUESTS
        or request.get("actor") != config["actor"] or request.get("thread") != config["thread"]
        or not isinstance(request.get("message"), str)
    ):
        raise PermissionError("Request outside the registered web scoring route")
    context = request_digest(request["actor"], request["thread"], request["message"], request["text"])
    advice = request.get("advice")
    if not isinstance(advice, dict) or type(advice.get("power_before")) is not bool:
        raise PermissionError("Missing scored observation")
    try:
        verify(key, advice, context, advice["power_before"])
    except ValueError as error:
        raise PermissionError("Score does not match the authorized turn") from error

    def field_checked_score(_cfg, _text, power):
        # prepare independently refetched this bound lamp; check state and expiry again.
        return verify(key, advice, context, power)

    return run_turn(config, request, call_device, field_checked_score, still_enrolled)


def lamp_target_config(config, handle):
    if handle is not None:
        target = config.get("additional_lamps", {}).get(handle)
        if not target:
            raise PermissionError("Target is outside this site's lamp grants")
        config = {
            **config,
            "target": target,
            "grant": json.dumps([config["grant"], handle], separators=(",", ":")),
            "lamp_cli": [*config["lamp_cli"], "--target", handle],
        }
    return config


class PowerIdentity:
    """One short-lived pair of identity probes. Never prepare a lamp or an action."""

    def __init__(self, worker, monitor, config_path, enrollment):
        self.worker = worker
        self.monitor = monitor
        encoded = json.dumps(enrollment, sort_keys=True, separators=(",", ":")).encode()
        self.expected = b"udp-v1 " + hashlib.sha256(encoded).hexdigest().encode()
        self.with_names = b"udp-names-v1 " + hashlib.sha256(encoded).hexdigest().encode()
        self.joint = b"udp-joint-v1 " + hashlib.sha256(encoded).hexdigest().encode()
        self.setting = config_path.with_name("lamp-identity.txt")
        self.lock = threading.Lock()
        self.slot = None

    def enabled(self, *, alongside_names=False, joint=False):
        # Bind this local opt-in to exactly one active enrollment.
        try:
            with self.setting.open("rb") as stream:
                mode = stream.read(len(self.with_names) + 1)
                if joint:
                    return mode == self.joint
                return mode == self.with_names or (not alongside_names and mode in (self.expected, self.joint))
        except OSError:
            return False

    def prepare(self, message, active):
        # HTTP threads share one native pipe. Drop overlapping hints instead
        # of queueing work or occupying a second gateway connection.
        if not self.enabled() or not active():
            return False
        with self.lock:
            if self.slot and (not self.slot[2].done() or time.monotonic() - self.slot[1] <= .25):
                return False
            pending = Future()
            started = time.monotonic()
            self.slot = message, started, pending
        result = None
        try:
            prepared, marker = self.worker.probe_while_reading(
                lambda _: self.monitor.prepare_power_reader(), None, require_marker=True)
            if marker and active() and self.enabled() and 0 <= time.monotonic() - started <= .25:
                result = prepared, marker
        finally:
            pending.set_result(result)
        return result is not None

    def claim(self, message, target, active):
        # Called only after the real request passed signature and grant checks.
        with self.lock:
            if not self.slot or self.slot[0] != message:
                return None
            _, started, pending = self.slot
            self.slot = None
        if (target["gateway_identity"] != self.monitor.config["gateway_identity"]
                or target.get("interface") != self.monitor.config.get("interface") or not self.enabled()):
            return None
        remaining = .25 - (time.monotonic() - started)
        if not 0 < remaining <= .25:
            return None
        try:
            pair = pending.result(timeout=remaining)
        except TimeoutError:
            return None
        if not pair or not self.enabled() or time.monotonic() - started > .25:
            return None
        if not active():
            raise PermissionError("Enrollment changed during gateway verification")
        # Each monitor independently rechecks identity, interfaces and age.
        # A replaced worker cannot consume an old marker.
        prepared, marker = pair
        return self.monitor.consume_power_reader(prepared), marker

    def consume(self, message, target, active):
        from site_lamp_status import named_lamps

        pair = self.claim(message, target, active)
        if pair is None:
            return None
        reader, marker = pair
        if self.enabled(alongside_names=True):
            return self.worker.probe_while_reading(
                partial(named_lamps, reader=reader), target, previous=marker)
        return named_lamps(target, reader=reader), marker


def prepare_identity(server, config, request, active):
    from site_field_process import NAMED_LAMP_RELEASE

    identity = getattr(server, "power_identity", None)
    if (not identity or config.get("environment") != "office" or config.get("grant_mode") != "repeatable"
            or not config.get("web_score_key_file") or not config.get("lamp_cli")
            or config["lamp_cli"][-1] != NAMED_LAMP_RELEASE
            or not isinstance(request, dict) or request.keys() != {"actor", "thread", "message"}
            or any(request[k] != config[k] for k in ("actor", "thread"))
            or not isinstance(request["message"], str) or not 1 <= len(request["message"]) <= 200
            or request["message"].startswith("cron:") or not active()):
        raise PermissionError("Identity preparation unavailable")
    identity.prepare(request["message"], active)
    # Do not reveal probe results, a private pipe marker, or any device data.
    return {"device_commands_sent": 0}


class LampObservation:
    """The HTTP handler alone can select the resident worker's checked read."""

    def __init__(self, read, combine):
        self.read = read
        self.combine = combine

    def __call__(self, target):
        return self.read(target)


def power_handlers(worker, read, on_ack, *, identity=None, message=None, active=None, records=None, on_sample=None):
    """Bind the private probe to this invocation, never to the HTTP request body."""
    probe = finished = checked = None
    elapsed = {}

    def combine(target, advice, baseline=None):
        nonlocal probe, finished, checked
        if identity is None or not identity.enabled(joint=True):
            return False
        started = time.perf_counter()
        pair = identity.claim(message, target, active)
        if not pair and baseline is not None:
            # A scheduled hint can win the slot between claim and prepare.
            # prepare() then returns False even for this exact message. Claim
            # once under the original age, enrollment and target checks. This
            # neither starts another probe nor retries a device command.
            identity.prepare(message, active)
            if identity.enabled(joint=True) and active():
                pair = identity.claim(message, target, active)
        if not pair:
            return False
        reader, probe = pair
        # The worker independently checks the name and the complete lamp
        # state on the same gateway under the physical lock before writing.
        checked = {"host": reader.host, "advice": advice}
        if baseline is not None:
            checked["baseline"] = baseline
        finished = time.perf_counter()
        elapsed.update(prepared_identity=True, both=round(1000 * (finished - started)))
        return True

    def observe(target):
        nonlocal probe, finished
        started = time.perf_counter()
        pair = identity.consume(message, target, active) if identity is not None else None
        if pair is None:
            if identity is not None and not active():
                raise PermissionError("Enrollment changed before gateway verification")
            rows, probe = worker.probe_while_reading(read, target, elapsed=elapsed)
        else:
            rows, probe = pair
            # The private ledger distinguishes a prepared identity from the
            # usual simultaneous name and gateway probes.
            elapsed["prepared_identity"] = True
            elapsed["both"] = round(1000 * (time.perf_counter() - started))
        finished = time.perf_counter()
        return rows

    def dispatch(local, *args):
        def run(*cmd, **kwargs):
            if probe is not None and finished is not None:
                elapsed["to_worker"] = round(1000 * (time.perf_counter() - finished))
            if checked is not None:
                kwargs["checked_lamp"] = checked
                if on_sample is not None and "baseline" in checked:
                    kwargs["on_power_sample"] = on_sample
            return worker.run_command(*cmd, **kwargs, on_power_ack=on_ack, gateway_probe=probe)

        return device(local, *args, run_command=run, preflight_ms=elapsed, records=records)

    return dispatch, LampObservation(observe, combine)


def absolute_lamp_turn(config, request, call_device, still_enrolled, read=None, *, records=None):
    """Apply the scored power goal to the bound lamp without using an earlier open message."""
    from lamp_score_receipt import lamp_context, request_digest, verify_named
    from site_field_process import NAMED_LAMP_RELEASE
    from site_lamp_status import named_lamps

    required = {"actor", "thread", "message", "text", "advice"}
    if (not isinstance(request, dict) or request.keys() - {"target_handle", "baseline"} != required
            or not config.get("web_score_key_file") or config.get("grant_mode") != "repeatable"
            or any(request[k] != config[k] for k in ("actor", "thread"))
            or not isinstance(request["text"], str) or not 1 <= len(request["text"]) <= 1500
            or not isinstance(request["message"], str) or not 1 <= len(request["message"]) <= 200
            or not config.get("lamp_cli") or config["lamp_cli"][-1] != NAMED_LAMP_RELEASE
            or not still_enrolled() or not approval_active(config)):
        raise PermissionError("Missing enrolled absolute power executor")
    handle = request.get("target_handle")
    if handle is not None and (not isinstance(handle, str) or not re.fullmatch("[0-9a-f]{64}", handle)):
        raise PermissionError("Invalid lamp handle")
    local = lamp_target_config(config, handle)
    target = local["target"]
    actor, thread, message, text = (request[k] for k in ("actor", "thread", "message", "text"))
    context = lamp_context(actor, thread, message, text, handle)
    advice = request["advice"]
    if not isinstance(advice, dict) or not isinstance(advice.get("lamp_name"), str):
        raise PermissionError("Missing named power decision")
    name = advice["lamp_name"]

    def verify():
        try:
            return verify_named(config["web_score_key_file"], advice, context, name)
        except (ValueError, TypeError) as error:
            raise PermissionError("Invalid absolute power decision") from error

    verify()
    before, action = advice["power_before"], advice["model_action"]
    if action not in ("turn_on", "turn_off", "keep"):
        raise PermissionError("Scored action is outside the power capability")
    goal = before if action == "keep" else action == "turn_on"
    if goal is before and action != "keep":
        raise PermissionError("Power action conflicts with its signed observation")
    lookup = {**target, "interface": config.get("interface"), "read_nodes": [target]}
    baseline = request.get("baseline")
    if "baseline" in request:
        from lamp_score_receipt import verify_lamp_baseline

        try:
            verify_lamp_baseline(config["web_score_key_file"], context, advice, baseline)
        except (ValueError, TypeError, OverflowError, KeyError) as error:
            raise PermissionError("Invalid signed lamp baseline") from error
        if goal is before:
            raise PermissionError("A baseline requires a power change")
    if not (goal is not before and isinstance(read, LampObservation) and read.combine(lookup, advice, baseline)):
        if baseline is not None:
            raise PermissionError("No prepared registered lamp reader")
        rows = (read or named_lamps)(lookup)["lamps"]
        if len(rows) != 1 or rows[0]["name"] != name or rows[0]["bound"] is not True or rows[0]["online"] is not True:
            raise PermissionError("Model target differs from the enrolled lamp")
    if not still_enrolled() or not approval_active(config):
        raise PermissionError("Room grant changed during observation")
    verify()
    key = request_digest(actor, thread, message, "")
    scope = hashlib.sha256(json.dumps(context, separators=(",", ":")).encode()).hexdigest()
    receipt = dict(environment=config["environment"], lamp_name=name, message=message,
                   model_action=action, model_ms=advice["inference_ms"], requested_power=goal)
    if handle is not None:
        receipt["target_handle"] = handle
    try:
        field = call_device(local, "set-power", "on" if before else "off", "on" if goal else "off", key, scope)
    except FieldProcessError as error:
        if error.field_code == "lamp_name_mismatch":
            raise PermissionError("Model target differs from the enrolled lamp") from error
        return {**receipt, "status": "pending_reconciliation", "executed": None}
    except (ValueError, OSError, subprocess.TimeoutExpired):
        return {**receipt, "status": "pending_reconciliation", "executed": None}
    return absolute_field_receipt(local, receipt, before, goal, field, records=records)


def absolute_field_receipt(local, receipt, before, goal, field, *, records=None):
    message = receipt["message"]
    if field.get("requested_power") != ("on" if goal else "off") or field.get("restore_power") != ("on" if before else "off"):
        return {**receipt, "status": "pending_reconciliation", "executed": None}
    if field.get("status") == "no_change" and before is goal and field.get("write_attempts_upper_bound") == 0:
        return {**receipt, "status": "already_at_state", "power_after": goal, "executed": False}
    if (field.get("status") == "applied" and before is not goal and field.get("write_attempts_upper_bound") == 1
            and field.get("last_write_acknowledged") is True):
        previous = field.get("superseded_trial")
        if not goal and previous is not None:
            if not isinstance(previous, str) or not re.fullmatch("[0-9a-f]{32}", previous):
                return {**receipt, "status": "pending_reconciliation", "executed": None}
            if records is None:
                single = PowerRecords(local)
                single.closures.append((previous, message))
                single.save()
            else:
                records.closures.append((previous, message))
        return {**receipt, "status": "power_observed", "power_after": goal, "gateway_ack": True, "executed": True}
    return {**receipt, "status": "pending_reconciliation", "executed": None}


def signed_group_plan(config, request, still_enrolled):
    """Derive the same private command on both sides of the resident pipe."""
    from lamp_score_receipt import lamp_context, request_digest, verify_lamp_group
    from site_field_process import NAMED_LAMP_RELEASE

    if (not isinstance(request, dict) or request.keys() - {"group_baseline"} != {"actor", "thread", "message", "text", "advice"}
            or not all(request[k] == config[k] for k in ("actor", "thread"))
            or not isinstance(request["message"], str) or not 1 <= len(request["message"]) <= 200
            or not isinstance(request["text"], str) or not 1 <= len(request["text"].strip()) <= 512
            or not config.get("web_score_key_file") or config.get("grant_mode") != "repeatable"
            or not config.get("lamp_cli") or config["lamp_cli"][-1] != NAMED_LAMP_RELEASE
            or not still_enrolled() or not approval_active(config)):
        raise PermissionError("Missing group enrollment")
    actor, thread, message, text = (request[k] for k in ("actor", "thread", "message", "text"))
    context = request_digest(actor, thread, message, text)
    def verify():
        try:
            if "group_baseline" in request:
                from lamp_score_receipt import verify_group_baseline

                verify_group_baseline(config["web_score_key_file"], context, request["advice"], request["group_baseline"])
                return request["advice"]
            return verify_lamp_group(config["web_score_key_file"], request["advice"], context)
        except (TypeError, ValueError) as exc:
            raise PermissionError("Invalid group decision") from exc

    advice = verify()
    members = advice["members"]
    locals_ = [lamp_target_config(config, m["handle"]) for m in members]
    targets = [local["target"] for local in locals_]
    primary = config["target"]
    if any(t["product_type"] != 3 or (t["room_id"], t["gateway_identity"]) !=
           (primary["room_id"], primary["gateway_identity"]) for t in targets):
        raise PermissionError("Mixed room or gateway")
    selection = {**primary, "interface": config.get("interface"), "read_nodes": targets,
                 "additional_lamps": {str(t["node_id"]): m["handle"]
                                      for t, m in zip(targets, members) if m["handle"]}}

    def check_names(observed):
        if (len(observed) != len(members) or any(row.get("name") != m["name"] or row.get("target_handle") != m["handle"]
                or row.get("online") is not True or row.get("bound") is not True for row, m in zip(observed, members))):
            raise PermissionError("Group differs from named field bindings")
        if not still_enrolled() or not approval_active(config):
            raise PermissionError("Group grant changed")
        verify()
    group = request_digest(actor, thread, message, "")
    command = {"group": group, "members": []}
    if advice["model_action"] != "set_member_power":
        command["goal"] = advice["model_action"] == "turn_on"
    for member in members:
        child = member["message"]
        child_context = lamp_context(actor, thread, child, text, member["handle"])
        scope = hashlib.sha256(json.dumps(child_context, separators=(",", ":")).encode()).hexdigest()
        entry = {"target": member["handle"], "message": request_digest(actor, thread, child, ""),
                 "context": scope, "before": member["before"]}
        if "goal" in member:
            entry["goal"] = member["goal"]
        command["members"].append(entry)
    args = ["set-group-power", json.dumps(command, separators=(",", ":")), str(advice["issued_at"] + 120)]
    return selection, check_names, locals_, command, args


def absolute_lamp_group_turn(config, request, call_device, still_enrolled, read=None, *, resident=None):
    from site_lamp_status import named_lamps

    selection, check_names, locals_, command, args = signed_group_plan(config, request, still_enrolled)
    message, advice, group = request["message"], request["advice"], command["group"]
    members = advice["members"]
    if resident is None:
        if "group_baseline" in request:
            raise PermissionError("Group observation requires the resident worker")
        check_names((read or named_lamps)(selection)["lamps"])
    else:
        # Only the pinned resident worker can verify the signed selection on
        # its own in-lock read. Never hand the employee envelope to a CLI.
        call_device = partial(device, run_command=partial(resident, checked_group=request))
    pending = {"message": message, "status": "pending_reconciliation", "executed": None}
    try:
        result = call_device(config, *args)
    except FieldProcessError as error:
        if error.field_code == "lamp_name_mismatch":
            raise PermissionError("Group differs from signed selection") from error
        return pending
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return pending
    if not isinstance(result, dict):
        return pending
    if (set(result) == {"group", "blocked_member", "status", "executed"}
            and result["group"] == group and result["status"] == "previous_power_unresolved"
            and result["executed"] is False):
        for target, member in zip(command["members"], members, strict=True):
            if target["message"] == result["blocked_member"]:
                return {"message": message, "status": "previous_power_unresolved",
                        "blocked_member": member["message"], "executed": False}
        return pending
    if (result.get("group") != group or result.get("status") not in ("verified", "requires_review")
            or not isinstance(result.get("members"), list) or len(result["members"]) != len(members)):
        return pending
    items = []
    records = PowerRecords(config)
    for row, m, local, target in zip(result["members"], members, locals_, command["members"]):
        if (not isinstance(row, dict) or row.get("message") != target["message"]
                or type(row.get("readback_matched")) is not bool or not isinstance(row.get("field"), dict)):
            return pending
        goal = m["goal"] if "goal" in m else command["goal"]
        action = "turn_on" if goal else "turn_off"
        receipt = {"environment": config["environment"], "message": m["message"], "lamp_name": m["name"],
                   "requested_power": goal, "model_ms": advice["inference_ms"],
                   "model_action": "keep" if goal is m["before"] else action}
        if m["handle"] is not None:
            receipt["target_handle"] = m["handle"]
        if not row["readback_matched"] or (goal is not m["before"] and result.get("packet_acknowledged") is not True):
            item = {**receipt, "status": "pending_reconciliation", "executed": None}
        else:
            item = absolute_field_receipt(local, receipt, m["before"], goal, row["field"], records=records)
        items.append(item)
    records.save()
    status = "verified" if all(i["status"] in ("power_observed", "already_at_state") for i in items) else "requires_review"
    return {"message": message, "status": status, "packet_acknowledged": result.get("packet_acknowledged"), "members": items}


def named_lamp_turn(config, request, call_device, still_enrolled, read=None):
    from lamp_score_receipt import lamp_context, named_command, verify_named
    from site_lamp_status import named_lamps, registered_gateway_reader

    if (
        not isinstance(request, dict) or not config.get("web_score_key_file")
        or config.get("grant_mode") != "repeatable" or not config.get("target")
        or any(request.get(k) != config[k] for k in ("actor", "thread"))
        or not isinstance(request.get("message"), str) or not 0 < len(request["message"]) <= 200
        or not still_enrolled() or not approval_active(config)
    ):
        raise PermissionError("Missing repeatable grant on the target")
    command = named_command(request.get("text"))
    if not command:
        raise PermissionError("Expected a single named power request")
    name, goal = command
    handle = request.get("target_handle")
    key = config["web_score_key_file"]
    try:
        context = lamp_context(request["actor"], request["thread"], request["message"], request["text"], handle)
        advice = verify_named(key, request.get("advice"), context, name)
    except ValueError as exc:
        raise PermissionError("Invalid named lamp score") from exc
    config = lamp_target_config(config, handle)
    target = config["target"]
    read_config = {**target, "interface": config.get("interface"), "read_nodes": [target]}

    def observed(reader=None):
        sample = read(read_config) if read is not None else named_lamps(read_config, reader=reader)
        observations = sample["lamps"]
        if len(observations) != 1 or observations[0]["name"] != name or observations[0]["bound"] is not True:
            raise PermissionError("Name does not identify the field executor's bound node")
        return observations[0]["power"] if observations[0]["online"] is True else None

    power = advice["power_before"]
    actual = observed()
    receipt = {"lamp_name": name, "message": request["message"], "environment": config["environment"]}
    if handle is not None:
        receipt["target_handle"] = handle
    action = "keep" if goal is power else ("turn_on" if goal else "turn_off")
    if advice["model_action"] != action:
        return {**receipt, "status": "action_held", "executed": False}
    if not goal and not power:
        if actual is False:
            return {**receipt, "status": "already_at_state", "power_after": False, "executed": False}
        return {**receipt, "status": "observation_failed", "executed": False}
    if not goal and not request.get("restore_for"):
        return {**receipt, "status": "restore_unmatched", "executed": False}

    def valid():
        verify_named(key, advice, context, name)
        return still_enrolled()

    # Reuse the installed executor and its original open/restore ledger and scope.
    canonical = {**request, "text": "打开办公室演示灯" if goal else RESTORE_REQUEST}
    def checked_score(_config, _text, current):
        if current is not power:
            raise ValueError("Lamp changed after model inference")
        return advice

    # Overlap the next LAN discovery with the read-only preparation. Never
    # share the result between turns. Node, name, room and current power are
    # still fetched at dispatch, and the field CLI performs its own checks.
    with ExitStack() as resources:
        discovery = None

        def discover():
            reader = registered_gateway_reader(read_config)
            return reader, time.monotonic()

        def checked_device(local, *args):
            nonlocal discovery
            if args[0] == "prepare" and goal and not power and read is None:
                pool = resources.enter_context(ThreadPoolExecutor(max_workers=1))
                discovery = pool.submit(discover)
            if args[0] in ("apply", "restore"):
                reader = None
                if discovery is not None:
                    resolved, completed = discovery.result()
                    if time.monotonic() - completed <= 2:
                        reader = resolved
                if not valid() or observed(reader) is not power or goal is power:
                    raise ValueError("Lamp changed before dispatch")
            return call_device(local, *args)

        result = run_turn(config, canonical, checked_device, checked_score, valid)
    return {**result, **receipt}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _power_ack(self):
        # Opt-in only. The headers report acceptance and the ordinary JSON body
        # remains the sole result. EOF delimits it because its size is unknown.
        self._ack_started = True
        self.close_connection = True
        self.send_response(200)
        if getattr(self, "_observe_partial", False) or getattr(self, "_observe_sample", False):
            self.send_header("Content-Type", "application/x-ndjson")
        else:
            self.send_header("Content-Type", "application/json")
        self.send_header("Connection", "close")
        self.send_header("X-Office-Power-Ack", "1")
        self.end_headers()
        self.wfile.flush()

    def _power_sample(self):
        if getattr(self, "_ack_started", False) and self._observe_sample:
            self.wfile.write(b'{"stage":"power_sample"}\n')
            self.wfile.flush()

    def _group_partial(self):
        if getattr(self, "_ack_started", False) and self._observe_partial:
            self.wfile.write(b'{"stage":"group_partial"}\n')
            self.wfile.flush()

    def send_error(self, code, message=None, explain=None):
        if getattr(self, "_ack_started", False):
            # An empty body after the ACK is an unresolved write, never a
            # second HTTP response or a successful final observation.
            self.close_connection = True
            return
        super().send_error(code, message, explain)

    def do_POST(self):
        self.connection.settimeout(5)
        if self.path not in ("/request-purpose", "/prepare-lamp-identity", "/lamp-turn", "/scored-lamp-turn", "/named-lamp-turn", "/absolute-lamp-turn", "/absolute-lamp-group", "/curtain-turn",
                             "/room-curtain-turn", "/scene-curtain-request", "/curtain-request", "/channel-turn", "/property-turn", "/property-prepare-kelvin") or not hmac.compare_digest(
            self.headers.get("Authorization", "").encode(), self.server.auth
        ):
            return self.send_error(403)
        try:
            config = json.loads(self.server.config_path.read_bytes())
            if config["environment"] != self.server.environment:
                return self.send_error(503)
            if config != getattr(self.server, "enrollment", config):
                return self.send_error(403)
            size = int(self.headers.get("Content-Length", "0"))
            limit = 16384 if self.path == "/absolute-lamp-group" else 4096
            if not 0 < size <= limit or self.headers.get_content_type() != "application/json":
                raise ValueError("invalid request")

            def still_enrolled():
                stop = self.server.stop_directory
                if stop and (stop / f"stop-{os.getpid()}").exists():
                    return False
                try:
                    return approval_active(config) and json.loads(self.server.config_path.read_bytes()) == config
                except (OSError, ValueError):
                    return False

            request = json.loads(self.rfile.read(size))
            connect_node = getattr(self.server, "connect_node", registered_reader)
            if self.path == "/prepare-lamp-identity":
                result = prepare_identity(self.server, config, request, still_enrolled)
            elif self.path == "/request-purpose":
                if (not isinstance(request, dict) or set(request) != {"actor", "thread", "message", "text"}
                        or any(request[k] != config[k] for k in ("actor", "thread")) or not still_enrolled()):
                    return self.send_error(403)
                if (not isinstance(request["message"], str) or not 1 <= len(request["message"]) <= 200
                        or not isinstance(request["text"], str) or not 1 <= len(request["text"].strip()) <= 512):
                    return self.send_error(400)
                advice = model_decision(config, request["text"], "residential.request.purpose.v1", {})
                if not still_enrolled():
                    return self.send_error(403)
                result = {"message": request["message"], "advice": advice}
            elif self.path in ("/property-turn", "/property-prepare-kelvin"):
                if not config.get("property_policy_sha256"):
                    return self.send_error(403)
                from site_property_turn import property_turn

                result = property_turn(config, request, still_enrolled, connect=connect_node,
                                       prepare_kelvin=self.path == "/property-prepare-kelvin")
            elif self.path == "/channel-turn":
                if not config.get("channel_policy_sha256"):
                    return self.send_error(403)
                from site_channel_turn import channel_turn

                result = channel_turn(config, request, still_enrolled, connect=connect_node)
            elif self.path == "/scene-curtain-request":
                from site_scene_curtain import run
                result = run(config, request, still_enrolled, model_decision, connect=connect_node)
            elif self.path in ("/curtain-turn", "/room-curtain-turn", "/curtain-request"):
                if not config.get("curtain_policy_sha256"):
                    return self.send_error(403)
                from site_curtain_turn import curtain_turn

                score = model_decision
                current_grant = still_enrolled
                signed_goal = None
                room_score = self.path == "/room-curtain-turn"
                raw_request = self.path == "/curtain-request"
                if raw_request and isinstance(request, dict) and "expected_position" in request:
                    signed_goal = request.pop("expected_position")
                    if type(signed_goal) is not int or not 0 <= signed_goal <= 100:
                        return self.send_error(400)
                if room_score and not config.get("curtain_web_score_key_file"):
                    return self.send_error(403)
                if config.get("curtain_web_score_key_file"):
                    from lamp_score_receipt import curtain_context, verify_curtain, verify_room_curtain

                    if not isinstance(request, dict) or set(request) != {"actor", "thread", "message", "text", "advice"}:
                        return self.send_error(403)
                    advice = request.pop("advice")
                    context = curtain_context(
                        request["actor"], request["thread"], request["message"], request["text"], config["curtain_policy_sha256"]
                    )
                    key = config["curtain_web_score_key_file"]

                    def verify_score():
                        if room_score:
                            return verify_room_curtain(key, advice, context, config.get("curtain_room_label"))
                        return verify_curtain(key, advice, context)

                    try:
                        verified = verify_score()
                        if room_score:
                            signed_goal = verified["proposed_position"]
                        elif raw_request:
                            proposal = verified["proposed_position"]
                            if verified["model_action"] != "set_position" or type(proposal) is not int or (
                                    signed_goal is not None and signed_goal != proposal):
                                return self.send_error(403)
                            signed_goal = proposal
                    except (ValueError, TypeError):
                        return self.send_error(403)

                    def score(_cfg, _text, _schema, observation):
                        verified = verify_score()
                        if verified["position_before"] != observation["position"]:
                            raise ValueError("Curtain moved since the web score")
                        return verified

                    def current_grant():
                        try:
                            verify_score()
                        except (ValueError, OSError):
                            return False
                        return still_enrolled()

                result = curtain_turn(config, request, score, current_grant, connect=connect_node,
                                      signed_goal=signed_goal, raw_request=raw_request)
            else:
                if self.server.environment == "office" and not config.get("lamp_cli"):
                    return self.send_error(403)
                if self.path == "/absolute-lamp-group":
                    worker = getattr(self.server, "field_worker", None)
                    resident = None
                    if (worker is not None and self.server.environment == "office"
                            and self.headers.get("X-Office-Observe-Power") == "1"):
                        resident = partial(worker.run_command, on_power_ack=self._power_ack)
                        self._observe_partial = self.headers.get("X-Office-Observe-Group") == "1"
                        if self._observe_partial:
                            resident = partial(resident, on_group_partial=self._group_partial)
                    result = absolute_lamp_group_turn(config, request, self.server.call_device, still_enrolled,
                                                      read=getattr(self.server, "read_named_lamps", None),
                                                      resident=resident)
                elif self.path == "/absolute-lamp-turn":
                    records = PowerRecords(config)
                    call_device = self.server.call_device
                    worker = getattr(self.server, "field_worker", None)
                    read = getattr(self.server, "read_named_lamps", None)
                    ack = self._power_ack if self.headers.get("X-Office-Observe-Power") == "1" else None
                    if worker is not None and read is not None and self.server.environment == "office":
                        self._observe_sample = ack is not None and self.headers.get("X-Office-Observe-Sample") == "1"
                        call_device, read = power_handlers(
                            worker, read, ack, identity=getattr(self.server, "power_identity", None), records=records,
                            on_sample=self._power_sample if self._observe_sample else None,
                            message=request.get("message") if isinstance(request, dict) else None, active=still_enrolled)
                    elif worker is not None and ack is not None:
                        call_device = partial(device, run_command=partial(worker.run_command, on_power_ack=ack),
                                              records=records)
                    try:
                        result = absolute_lamp_turn(config, request, call_device, still_enrolled,
                                                    read=read, records=records)
                    finally:
                        records.save()
                elif self.path == "/named-lamp-turn":
                    result = named_lamp_turn(config, request, self.server.call_device, still_enrolled,
                                             read=getattr(self.server, "read_named_lamps", None))
                elif self.path == "/scored-lamp-turn":
                    result = scored_lamp_turn(config, request, self.server.call_device, still_enrolled)
                else:
                    if config.get("web_score_key_file") and request.get("text") != RESTORE_REQUEST:
                        return self.send_error(403)
                    result = run_turn(config, request, self.server.call_device, still_enrolled=still_enrolled)
        except PermissionError:
            return self.send_error(403)
        except (OSError, sqlite3.Error, DomainError):
            return self.send_error(503)
        except (ValueError, TypeError, KeyError):
            return self.send_error(400)
        body = json.dumps(result).encode()
        if getattr(self, "_ack_started", False):
            if getattr(self, "_observe_partial", False) or getattr(self, "_observe_sample", False):
                body += b"\n"
            self.wfile.write(body)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18770)
    parser.add_argument("--stop-directory", type=Path)
    parser.add_argument(
        "--warm-model",
        action="store_true",
        help="Qualify the model on two synthetic power readings before a demo",
    )
    args = parser.parse_args()
    config = json.loads(args.config.read_bytes())
    if args.warm_model:
        for power, expected in ((False, "turn_on"), (True, "keep")):
            started = time.perf_counter()
            advice = model_advice(config, "打开办公室演示灯", power)
            if advice["model_action"] != expected:
                raise ValueError("warmup power contrast failed")
            print(
                json.dumps(
                    {
                        "synthetic": True,
                        "action": expected,
                        "roundtrip_ms": round(1000 * (time.perf_counter() - started)),
                    }
                )
            )
        raise SystemExit(0)
    if (
        config["environment"] not in ("office", "fixture")
        or (
            config["environment"] == "office"
            and not config.get("curtain_policy_sha256")
            and not config.get("channel_policy_sha256")
            and not config.get("property_policy_sha256")
            and (not isinstance(config.get("lamp_cli"), list) or not config["lamp_cli"])
        )
        or not any(config.get(k) for k in ("grant", "curtain_policy_sha256", "channel_policy_sha256", "property_policy_sha256"))
        or not config["actor"]
        or not config["thread"]
    ):
        parser.error("incomplete site grant")
    key = Path(config["web_key_file"]).read_bytes().strip()
    if len(key) < 32:
        parser.error("a site web credential is required")
    with ExitStack() as resources:
        _retain_turn_wal(resources, config, args.config, args.stop_directory)
        call_device = device
        worker = None
        if config["environment"] == "fixture":
            from office_lamp_fixture import LampFixture

            from ldm.home_mock import MockGateway

            call_device = LampFixture(resources.enter_context(MockGateway()))
        elif config.get("target") and config.get("lamp_cli"):
            from site_field_process import NAMED_LAMP_RELEASE, NativeFieldProcess

            if NativeFieldProcess.supports(config["lamp_cli"]):
                worker = resources.enter_context(NativeFieldProcess(config["lamp_cli"], args.config))
                if config["lamp_cli"][-1] == NAMED_LAMP_RELEASE and config.get("web_score_key_file"):
                    # Import while the child starts discovery. Every actual request
                    # still reloads its key and verifies both the score and snapshot.
                    from lamp_score_receipt import verify_lamp_group  # noqa: F401

                call_device = partial(device, run_command=worker.run_command)
        server = resources.enter_context(ThreadingHTTPServer(("127.0.0.1", args.port), Handler))
        server.call_device = call_device
        server.field_worker = worker
        server.config_path = args.config
        server.enrollment = config
        server.stop_directory = args.stop_directory
        server.environment = config["environment"]
        server.auth = b"Bearer " + key
        if config["environment"] == "office" and config.get("target") and config.get("web_score_key_file"):
            from site_lamp_status import RegisteredGatewayMonitor

            monitor = resources.enter_context(RegisteredGatewayMonitor(
                {**config, "gateway_identity": config["target"]["gateway_identity"]}, track_interfaces=True
            ))
            server.read_named_lamps = monitor.read_named_lamps
            server.connect_node = monitor.connect_node
            if worker is not None:
                server.power_identity = PowerIdentity(worker, monitor, args.config, config)
        from site_server import serve

        serve(server, args.stop_directory)
