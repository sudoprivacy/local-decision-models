"""Execute a new absolute power decision under the commissioned field program's lock."""

import json
import re
import secrets
import time


def prepare_after_absolute_off(prepare, db, policy, previous, wanted):
    """A confirmed absolute OFF can be followed by a regular open on the same lamp."""
    if (previous is None or previous["binding"] != policy.binding() or previous["phase"] != "applied"
            or previous["wanted"] or previous["attempts"] != 1 or previous["ack"] != 1
            or not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='absolute_power_messages'").fetchone()):
        return prepare(db, policy, previous, wanted)
    absolute = db.execute("SELECT receipt FROM absolute_power_messages WHERE trial=? AND binding=? AND goal=0",
                          (previous["id"], policy.binding())).fetchone()
    if not absolute or not absolute[0] or json.loads(absolute[0]).get("status") != "applied":
        return prepare(db, policy, previous, wanted)
    # The caller holds the physical lamp lock. Preserve the confirmed receipt on replay.
    prepared = prepare(db, policy, None, wanted)
    with db:
        db.execute("UPDATE trials SET phase='superseded' WHERE id=?", (previous["id"],))
    return prepared


def power_tables(db):
    db.execute("""CREATE TABLE IF NOT EXISTS absolute_power_messages (
        message TEXT PRIMARY KEY, context TEXT NOT NULL, binding TEXT NOT NULL,
        before_power INTEGER NOT NULL, goal INTEGER NOT NULL, trial TEXT, receipt TEXT)""")
    db.execute("CREATE TABLE IF NOT EXISTS absolute_superseded (trial TEXT PRIMARY KEY, previous TEXT NOT NULL)")


class PriorPowerPending(ValueError):
    """The gateway acknowledged a prior request but its readback did not match."""


def previous_trial(field, db, policy, *, late_scope=None, before=None, authorize=None, check_name=None):
    binding = policy.binding()
    db.execute("CREATE TABLE IF NOT EXISTS lamp_bindings(binding TEXT PRIMARY KEY, physical TEXT NOT NULL)")
    db.execute("INSERT OR IGNORE INTO lamp_bindings VALUES (?,?)", (binding, policy.physical_key()))
    if db.execute("SELECT 1 FROM trials t LEFT JOIN lamp_bindings b ON b.binding=t.binding "
                  "WHERE b.binding IS NULL AND t.phase NOT IN ('restored','manual_closed','superseded','no_change') "
                  "LIMIT 1").fetchone():
        raise ValueError("Unresolved legacy field trial")
    previous = db.execute("SELECT t.* FROM trials t JOIN lamp_bindings b ON b.binding=t.binding "
                          "WHERE b.physical=? ORDER BY t.rowid DESC LIMIT 1", (policy.physical_key(),)).fetchone()
    if previous and previous["phase"] not in field.TERMINAL:
        applied = (previous["phase"] == "applied" and previous["attempts"] == 1 and previous["ack"] == 1
                   and previous["binding"] == binding)
        expired = previous["phase"] == "prepared" and time.time() >= previous["expires"]
        if not (applied or expired):
            if (previous["phase"] == "manual_recovery" and previous["binding"] == binding
                    and previous["ack"] == 1 and previous["error"] == "lamp_readback_mismatch"):
                if late_scope and authorize:
                    from reconcile_late_group import settle_before_new_turn

                    if check_name is not None:
                        check_name(field._reader(policy), policy)
                    try:
                        settle_before_new_turn(field, db, policy, previous, late_scope, before, authorize)
                    except (KeyError, TypeError, ValueError, field.DomainError, OSError) as exc:
                        raise PriorPowerPending("Earlier field operation unresolved") from exc
                    # A late observation is separate from the original receipt.
                    return None
                raise PriorPowerPending("Earlier field operation unresolved")
            raise ValueError("Earlier field operation unresolved")
    return previous


def reserve_power(field, db, policy, message, context, initial, goal, previous):
    binding = policy.binding()
    before = initial.power
    if initial.power == goal:
        receipt = {"status": "no_change", "requested_power": "on" if goal else "off",
                   "restore_power": "on" if before else "off", "write_attempts_upper_bound": 0}
        db.execute("INSERT INTO absolute_power_messages VALUES (?,?,?,?,?,NULL,?)",
                   (message, context, binding, before, goal, json.dumps(receipt)))
        return None, None, receipt

    # Supersede the earlier plan and reserve the new one atomically.
    # Preserve its actual ACK, attempts, baseline and original expiry for audit.
    trial = secrets.token_hex(16)
    superseded = previous["id"] if previous and previous["phase"] not in field.TERMINAL else None
    if superseded:
        db.execute("INSERT INTO absolute_superseded VALUES (?,?)", (trial, superseded))
        db.execute("UPDATE trials SET phase='superseded' WHERE id=?", (previous["id"],))
    db.execute("INSERT INTO trials(id,binding,initial,wanted,expires,phase) VALUES(?,?,?,?,?,'prepared')",
               (trial, binding, initial.model_dump_json(by_alias=True), goal, time.time() + field.PLAN_SECONDS))
    db.execute("INSERT INTO absolute_power_messages VALUES (?,?,?,?,?,?,NULL)",
               (message, context, binding, before, goal, trial))
    return trial, superseded, None


class FinalObservationRejected(ValueError):
    """The optional baseline comparison did not obtain a verified live state."""


def set_power(field, token, target, message, context, before, goal, *, late_scope=None, enrolled=None,
              initial_read=None, check_name=None):
    if (not all(isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s) for s in (message, context))
            or type(before) is not bool or type(goal) is not bool):
        raise ValueError("Invalid absolute power request")
    directory = field._policy_directory()

    def authorize():
        if late_scope and not (enrolled and enrolled()):
            raise ValueError("Enrollment changed")
        return field._selected_policy(directory, token, target)

    policy = authorize()
    binding = policy.binding()
    with field._trial_store(directory) as db:
        power_tables(db)
        stored = db.execute("SELECT * FROM absolute_power_messages WHERE message=?", (message,)).fetchone()
        if stored:
            # Replays still require today's live identity, but never reapply.
            if check_name is not None:
                check_name(field._reader(policy), policy)
            if (stored["context"], stored["binding"], stored["before_power"], stored["goal"]) != (
                context, binding, before, goal
            ):
                raise ValueError("Message belongs to another decision")
            if stored["receipt"]:
                return json.loads(stored["receipt"])
            # The process may have stopped after reserving a write. Never dispatch it twice.
            recovered = field._receipt(db, stored["trial"])
            if recovered.get("status") == "applied" and recovered.get("last_write_acknowledged") is True:
                prior = db.execute("SELECT previous FROM absolute_superseded WHERE trial=?", (stored["trial"],)).fetchone()
                if prior:
                    recovered["superseded_trial"] = prior[0]
                with db:
                    db.execute("UPDATE absolute_power_messages SET receipt=? WHERE message=?", (json.dumps(recovered), message))
            return recovered

        with db:
            previous = previous_trial(field, db, policy, late_scope=late_scope, before=before, authorize=authorize,
                                      check_name=check_name)
            # Earlier settlement may itself read a lamp. Only this snapshot
            # can start independent discovery for the upcoming native check.
            initial = (initial_read or field._state)(field._reader(policy), policy)
            if initial.power != before or (late_scope and authorize() != policy):
                raise ValueError("Lamp state changed after scoring")
            trial, superseded, receipt = reserve_power(field, db, policy, message, context, initial, goal, previous)
            if receipt is not None:
                return receipt

        row = db.execute("SELECT * FROM trials WHERE id=?", (trial,)).fetchone()
        try:
            receipt = field._act(db, policy, row, "apply", trial, authorize)
        except FinalObservationRejected:
            # Only retire our own unspent reservation, still under the native
            # lock. Keep its message binding so a replay can never send it.
            with db:
                db.execute("""UPDATE trials SET phase='superseded', error='lamp_state_unverified'
                              WHERE id=? AND binding=? AND phase='prepared' AND attempts=0 AND ack IS NULL""",
                           (trial, binding))
            raise
        if superseded:
            receipt["superseded_trial"] = superseded
        with db:
            db.execute("UPDATE absolute_power_messages SET receipt=? WHERE message=?", (json.dumps(receipt), message))
        return receipt
