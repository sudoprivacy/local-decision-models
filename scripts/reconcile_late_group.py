"""Close one acknowledged group reservation after a late, exact lamp observation.

Run locally as the enrolled site operator. The original group, child receipt and
attempt count are immutable. This command cannot send a gateway control frame.
A later state is not evidence that the original command caused it.
"""

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def require(ok):
    if not ok:
        raise ValueError("Unmatched or unresolved group observation")


def reconcile(field, config, message, trial_sha256, *, target=None, commit=False, current):
    from ldm.site_approval import approval_active

    require(isinstance(message, str) and 0 < len(message) <= 200
            and re.fullmatch("[0-9a-f]{64}", trial_sha256) and type(commit) is bool)
    group = digest(json.dumps([config["actor"], config["thread"], message, ""], separators=(",", ":")))
    directory = field._policy_directory()

    def authorize():
        require(config.get("grant_mode") == "repeatable" and current() and approval_active(config))
        spec = config["target"] if target is None else config["additional_lamps"][target]
        token = Path(config["owner_token_file"]).read_text("utf8").strip()
        policy = field._selected_policy(directory, token, target)
        require(spec["product_type"] == 3 and all(spec[k] == getattr(policy, k)
                for k in ("room_id", "node_id", "gateway_identity")))
        return policy

    policy = authorize()
    with field._trial_store(directory) as db, db:
        db.execute("BEGIN IMMEDIATE")
        trial = db.execute("SELECT t.* FROM trials t JOIN lamp_bindings b ON b.binding=t.binding "
                           "WHERE b.physical=? ORDER BY t.rowid DESC LIMIT 1", (policy.physical_key(),)).fetchone()
        require(trial and trial["binding"] == policy.binding() and digest(trial["id"]) == trial_sha256
                and trial["phase"] == "manual_recovery" and trial["attempts"] == trial["ack"] == 1
                and trial["error"] == "lamp_readback_mismatch" and trial["wanted"] in (0, 1))
        before = field.LampState.model_validate_json(trial["initial"])
        goal = bool(trial["wanted"])
        require(before.power is not goal)
        expected = before.model_copy(update={"power": goal})
        child, = db.execute("SELECT * FROM absolute_power_messages WHERE trial=?", (trial["id"],)).fetchall()
        require(child["binding"] == policy.binding() and child["before_power"] == int(before.power)
                and child["goal"] == int(goal) and child["receipt"])
        receipt = json.loads(child["receipt"])
        require(all(receipt[k] == v for k, v in field._receipt_row(trial).items()))
        packet = db.execute("SELECT receipt FROM lamp_power_groups WHERE message=?", (group,)).fetchone()
        require(packet and packet[0])
        original = json.loads(packet[0])
        require(original["group"] == group and original["status"] == "requires_review"
                and original["packet_acknowledged"] is True and 2 <= len(original["members"]) <= 13)
        member, = [m for m in original["members"] if m["message"] == child["message"]]
        require(member["readback_matched"] is False and member["field"] == receipt)

        # Independent topology + node reads under the same native physical lock.
        # Leave every reservation untouched on drift, missing ACK or a stale binding.
        reader = field._reader(policy)
        start = time.time()
        require(field._state(reader, policy) == expected)
        time.sleep(0.25)
        require(field._state(reader, policy) == expected and authorize() == policy)
        end = time.time()
        require(0 <= end - start <= 10)
        if commit:
            db.execute("""CREATE TABLE IF NOT EXISTS late_group_observations(
                trial TEXT PRIMARY KEY, packet TEXT NOT NULL, child TEXT NOT NULL, binding TEXT NOT NULL,
                original_phase TEXT NOT NULL, observed TEXT NOT NULL, started REAL NOT NULL, finished REAL NOT NULL,
                packet_receipt_sha256 TEXT NOT NULL)""")
            db.execute("INSERT INTO late_group_observations VALUES (?,?,?,?,?,?,?,?,?)",
                       (trial["id"], group, child["message"], policy.binding(), trial["phase"],
                        expected.model_dump_json(by_alias=True), start, end, digest(packet[0])))
            # Retire this old reservation only. Never grant an undo, fabricate an
            # applied/manual-restoration receipt, or alter either replay record.
            require(db.execute("UPDATE trials SET phase='superseded' WHERE id=? AND binding=? "
                               "AND phase='manual_recovery' AND ack=1 AND attempts=1",
                               (trial["id"], policy.binding())).rowcount == 1)
        return dict(status="late_observation_recorded" if commit else "late_observation_matches",
                    original_result=original["status"], observed_power=goal, completed_at=end,
                    attempts=trial["attempts"], hardware_writes=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--turn-config", type=Path, required=True)
    parser.add_argument("--message", required=True, help="Original site group message in the enrolled thread")
    parser.add_argument("--trial-sha256", required=True, help="Reviewed SHA-256 of the exact native trial ID")
    parser.add_argument("--target", help="Existing additional lamp handle. Omit for the primary lamp.")
    parser.add_argument("--commit", action="store_true", help="Record the late observation and retire the reservation")
    args = parser.parse_args()
    data = args.turn_config.read_bytes()
    config = json.loads(data)
    _, flag, cli, archive, expected = config["lamp_cli"]
    require(flag == "-B" and Path(cli).name == "field_cli.py"
            and expected == "87e8b84f894aa2333f02ec5739a4c1976307afe4ac4ed27bb6d736036e8ce427"
            and hashlib.sha256(Path(archive).read_bytes()).hexdigest() == expected)
    sys.path.insert(0, archive)
    import ldm
    ldm.__path__.append(str(Path(cli).resolve().parents[1] / "src" / "ldm"))
    from ldm import lamp_control
    result = reconcile(lamp_control, config, args.message, args.trial_sha256, target=args.target,
                       commit=args.commit, current=lambda: args.turn_config.read_bytes() == data)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
