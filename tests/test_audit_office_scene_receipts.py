import hashlib
import json
import sqlite3
from contextlib import closing

import pytest

from scripts.audit_office_scene_receipts import classify, confirmed, summarize, timing


def item(code, seq=0):
    return dict(message="group-" + hashlib.sha256(f"{code}/{seq}".encode()).hexdigest(),
                gateway_ack=True, executed=True, status="power_observed", requested_power=False, power_after=False)


def journal(n=1):
    return dict(scene={"name": "demo"}, initial={"changes": [{}] * n},
                report=dict(status="verified", complete=True, at_goal=3, targets=3, initially_at_goal=3 - n,
                            verified_writes=n, other_properties_unchanged=True,
                            timings_ms=dict(to_first_field_call=15, to_first_verified_receipt=170,
                                            to_final_result=235)))


@pytest.mark.parametrize("bad", [dict(gateway_ack=False), dict(executed=1), dict(power_after=0),
                                 dict(power_after=True), dict(message="other"), dict(status="started")])
def test_scene_report_alone_cannot_certify_a_write(bad):
    assert classify("verified", journal(), "a", [(0, item("a") | bad)]) == "unresolved"


def test_physical_receipt_types_and_member_index():
    contact = item("a") | dict(status="contact_observed", requested_closed=True, contact_after=True,
                               other_contacts_unchanged=True)
    assert confirmed("a", 0, contact)
    assert not confirmed("a", 1, contact)
    assert not confirmed("a", 0, contact | dict(other_contacts_unchanged=False))
    curtain = item("a") | dict(status="position_observed", requested_position=50, position_after=50,
                               target_after=50)
    assert confirmed("a", 0, curtain)
    assert not confirmed("a", 0, curtain | dict(target_after=51))
    assert not confirmed("a", 0, curtain | dict(requested_position=True, position_after=True, target_after=True))


def test_noop_and_unresolved_are_excluded_from_changed_timings():
    assert classify("verified", journal(0), "a", []) == "already_at_goal"
    assert classify("verified", journal(), "a", []) == "unresolved"
    assert classify("requires_review", journal(), "a", [(0, item("a"))]) == "unresolved"
    j = journal()
    j["report"]["timings_ms"]["to_first_field_call"] = 201
    assert not timing(j["report"], True)
    assert timing(j["report"], False) == {"to_final_result": 235}
    j["report"]["other_properties_unchanged"] = False
    assert classify("verified", j, "a", [(0, item("a"))]) == "unresolved"


def test_missing_ledger_never_created(tmp_path):
    ledger = tmp_path / "missing"
    with pytest.raises(sqlite3.OperationalError):
        summarize(ledger, dict(actor="emp", thread="thread"), "demo", 1)
    assert not ledger.exists()


def test_bound_history_separates_scheduled_and_direct_and_does_not_leak_ids(tmp_path):
    ledger = tmp_path / "history"
    binding = dict(actor="private-employee", thread="private-thread")
    with closing(sqlite3.connect(ledger)) as db, db:
        db.execute("CREATE TABLE batches (code,actor,thread,source,created,plan,state)")
        db.execute("CREATE TABLE batch_items (code,seq,data)")
        for i, tag in enumerate(("regular", "cron:event", "bad", "noop", "wrong-actor", "wrong-thread",
                                 "wrong-scene", "old", "missing-time")):
            j = journal(0 if tag == "noop" else 1)
            if tag == "wrong-scene":
                j["scene"]["name"] = "other"
            if tag == "missing-time":
                j["report"].pop("timings_ms")
            db.execute("INSERT INTO batches VALUES (?,?,?,?,?,?,?)", (
                str(i), "other" if tag == "wrong-actor" else binding["actor"],
                "other" if tag == "wrong-thread" else binding["thread"], tag, int(tag != "old"),
                json.dumps(j), "verified"))
            if tag not in ("noop", "bad"):
                db.execute("INSERT INTO batch_items VALUES (?,?,?)", (str(i), 0, json.dumps(item(str(i)))))
    before = ledger.read_bytes()
    rows = summarize(ledger, binding, "demo", 1)
    assert ledger.read_bytes() == before
    assert "private" not in json.dumps(rows)
    counts = {(r["source"], r["result"]): (r["runs"], r["timed_runs"]) for r in rows}
    assert counts == {("message", "changed"): (2, 1), ("message", "already_at_goal"): (1, 1),
                      ("message", "unresolved"): (1, 0), ("scheduled", "changed"): (1, 1)}
