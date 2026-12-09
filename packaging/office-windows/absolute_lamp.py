"""Execute a new absolute power decision under the commissioned field program's lock."""

import json
import re
import secrets
import time


def set_power(field, token, target, message, context, before, goal):
    if (not all(isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s) for s in (message, context))
            or type(before) is not bool or type(goal) is not bool):
        raise ValueError("Invalid absolute power request")
    directory = field._policy_directory()

    def authorize():
        return field._selected_policy(directory, token, target)

    policy = authorize()
    binding = policy.binding()
    with field._trial_store(directory) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS absolute_power_messages (
            message TEXT PRIMARY KEY, context TEXT NOT NULL, binding TEXT NOT NULL,
            before_power INTEGER NOT NULL, goal INTEGER NOT NULL, trial TEXT, receipt TEXT)""")
        stored = db.execute("SELECT * FROM absolute_power_messages WHERE message=?", (message,)).fetchone()
        if stored:
            if (stored["context"], stored["binding"], stored["before_power"], stored["goal"]) != (
                context, binding, before, goal
            ):
                raise ValueError("Message belongs to another decision")
            if stored["receipt"]:
                return json.loads(stored["receipt"])
            # The process may have stopped after reserving a write. Never dispatch it twice.
            return field._receipt(db, stored["trial"])

        with db:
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
                    raise ValueError("Earlier field operation unresolved")
            initial = field._state(field._reader(policy), policy)
            if initial.power != before:
                raise ValueError("Lamp state changed after scoring")
            if initial.power == goal:
                receipt = {"status": "no_change", "requested_power": "on" if goal else "off",
                           "restore_power": "on" if before else "off", "write_attempts_upper_bound": 0}
                db.execute("INSERT INTO absolute_power_messages VALUES (?,?,?,?,?,NULL,?)",
                           (message, context, binding, before, goal, json.dumps(receipt)))
                return receipt

            # Supersede the earlier plan and reserve the new one atomically.
            # Preserve its actual ACK, attempts, baseline and original expiry for audit.
            if previous and previous["phase"] not in field.TERMINAL:
                db.execute("UPDATE trials SET phase='superseded' WHERE id=?", (previous["id"],))
            trial = secrets.token_hex(16)
            db.execute("INSERT INTO trials(id,binding,initial,wanted,expires,phase) VALUES(?,?,?,?,?,'prepared')",
                       (trial, binding, initial.model_dump_json(by_alias=True), goal, time.time() + field.PLAN_SECONDS))
            db.execute("INSERT INTO absolute_power_messages VALUES (?,?,?,?,?,?,NULL)",
                       (message, context, binding, before, goal, trial))

        row = db.execute("SELECT * FROM trials WHERE id=?", (trial,)).fetchone()
        receipt = field._act(db, policy, row, "apply", trial, authorize)
        with db:
            db.execute("UPDATE absolute_power_messages SET receipt=? WHERE message=?", (json.dumps(receipt), message))
        return receipt
