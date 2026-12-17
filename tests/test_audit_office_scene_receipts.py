import hashlib
import json
import sqlite3
from contextlib import closing

import pytest

from scripts.audit_office_scene_receipts import (
    classify,
    confirmed,
    partial_evidence,
    phase_summary,
    summarize,
    timing,
    unit_sample,
    unit_summary,
)


def item(code, seq=0):
    return dict(message="group-" + hashlib.sha256(f"{code}/{seq}".encode()).hexdigest(),
                gateway_ack=True, executed=True, status="power_observed", requested_power=False, power_after=False)


def journal(n=1):
    return dict(scene={"name": "demo"}, initial={"changes": [dict(property="power", goal=False) for _ in range(n)]},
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


def test_echoing_a_different_goal_or_property_is_not_full_verification():
    for step in (dict(property="power", goal=True), dict(property="channel_power", goal=False),
                 dict(property="power", goal=0), {}, None):
        j = journal()
        j["initial"]["changes"] = [step]
        assert classify("verified", j, "a", [(0, item("a"))]) == "unresolved"
    receipt = item("a")
    assert classify("verified", journal(2), "a", [(0, receipt), (0, receipt)]) == "unresolved"
    assert classify("verified", journal(2), "a", [(2, item("a", 2)), (0, receipt)]) == "changed"


def test_partial_receipts_are_counted_only_for_bound_children():
    started = dict(status="started", message=item("a", 1)["message"])
    rows = [(0, item("a")), (1, started), (2, {"status": "private"}), (4, item("a", 4))]
    assert partial_evidence(journal(3), "a", rows) == (1, 0, 0, 1, 2)
    assert partial_evidence(journal(3), "b", rows) == (0, 0, 0, 0, 4)
    assert partial_evidence(journal(3), "a", rows + [rows[0]]) == (0, 0, 0, 1, 4)
    assert partial_evidence(journal(3), "a", [(0, None), (1, {"status": []})]) == (0, 0, 0, 0, 2)


def test_missing_ledger_never_created(tmp_path):
    ledger = tmp_path / "missing"
    with pytest.raises(sqlite3.OperationalError):
        summarize(ledger, dict(actor="emp", thread="thread"), "demo", 1)
    assert not ledger.exists()


def test_optional_phase_coverage_and_median_of_individual_fractions():
    rows = [
        dict(to_final_result=100, field_calls=10, member_scoring=15),
        dict(to_final_result=200, field_calls=180),
        dict(to_final_result=1000, field_calls=200),
        dict(to_final_result=1000),
    ]
    result = phase_summary(rows)
    assert result["phases"] == {"field_calls": dict(runs=3, median_ms=180),
                                "member_scoring": dict(runs=1, median_ms=15)}
    assert result["field_calls_share"] == dict(runs=3, median_percent=20)
    assert phase_summary([dict(to_final_result=0, field_calls=0)])["field_calls_share"] == {
        "runs": 0, "median_percent": None}


@pytest.mark.parametrize("invalid", [True, -1, 236, float("inf"), None, "40"])
def test_invalid_optional_phase_never_alters_total_or_exposes_unlisted_info(invalid):
    report = journal()["report"]
    report["timings_ms"].update(field_calls=invalid, private=15, initial_room_read=10)
    row = timing(report, True)
    assert row == dict(to_first_field_call=15, to_first_verified_receipt=170,
                       to_final_result=235, initial_room_read=10)


def test_bound_history_separates_scheduled_and_direct_and_does_not_leak_ids(tmp_path):
    ledger = tmp_path / "history"
    binding = dict(actor="private-employee", thread="private-thread")
    with closing(sqlite3.connect(ledger)) as db, db:
        db.execute("CREATE TABLE batches (code,actor,thread,source,created,plan,state)")
        db.execute("CREATE TABLE batch_items (code,seq,data)")
        for i, tag in enumerate(("regular", "cron:event", "bad", "noop", "wrong-actor", "wrong-thread",
                                 "wrong-scene", "old", "missing-time")):
            j = journal(0 if tag == "noop" else 1)
            if tag == "regular":
                j["report"]["field_units"] = [dict(property="power", members=1, verified=1, elapsed_ms=90)]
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
    assert sum(r["field_units"]["covered_runs"] for r in rows) == 1
    pending, = [r for r in rows if r["result"] == "unresolved"]
    assert pending["partial_evidence"] == [dict(runs=1, confirmed_power=0, confirmed_position=0,
                                              confirmed_contact=0, started_only=0, other_unverified=0)]
    assert all("partial_evidence" not in r for r in rows if r is not pending)
    counts = {(r["source"], r["result"]): (r["runs"], r["timed_runs"]) for r in rows}
    assert counts == {("message", "changed"): (2, 1), ("message", "already_at_goal"): (1, 1),
                      ("message", "unresolved"): (1, 0), ("scheduled", "changed"): (1, 1)}


def test_measurement_requires_matching_verified_counts_and_finite_times():
    report = journal()["report"]
    receipt = [(0, item("x"))]
    measurements = timing(report, True)
    unit = dict(property="power", members=1, verified=1, elapsed_ms=100)
    assert unit_sample(report, receipt, measurements) is None
    for override in (None, {"property": "private"}, {"property": []}, {"members": True},
                     {"verified": 0}, {"verified": True}, {"elapsed_ms": float("nan")},
                     {"elapsed_ms": True}, {"elapsed_ms": -1}, {"elapsed_ms": 236},
                     {"members": 2, "verified": 2}):
        report["field_units"] = [unit | override if override is not None else None]
        assert unit_sample(report, receipt, measurements) is None
    report["field_units"] = [unit]
    assert unit_sample(report, receipt, measurements) == ((("power", 1),), [100])
    assert unit_sample(report, [], measurements) is None
    assert unit_sample(report, receipt, {}) is None


def test_median_of_whole_runs_keeps_different_wave_shapes_separate():
    receipts = [(i, {"status": "contact_observed"}) for i in range(4)]

    def sample(widths, times):
        units = [dict(property="channel_power", members=n, verified=n, elapsed_ms=t)
                 for n, t in zip(widths, times, strict=True)]
        return unit_sample({"field_units": units}, receipts, {"to_final_result": 1000})

    two = [sample([3, 1], t) for t in ([10, 100], [100, 10], [40, 40])]
    report = unit_summary([*two, sample([2, 2], [10, 10])])
    assert report["covered_runs"] == 4
    other, majority = report["layouts"]
    assert (other["runs"], other["median_total_ms"]) == (1, 20)
    assert majority["median_total_ms"] == 110
    assert [u["median_ms"] for u in majority["units"]] == [40, 40]
    assert [u["members"] for u in majority["units"]] == [3, 1]
