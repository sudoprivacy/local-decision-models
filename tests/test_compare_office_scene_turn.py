"""Exercise the physical-scene evidence checker with isolated office-format records."""

import json
import sqlite3
from copy import deepcopy
from datetime import datetime

import pytest

from test_office_actuator_observations import sample_case
from test_office_scene_plan import site

import compare_office_scene_turn as check
import room_batch


def evidence(site, tmp_path, monkeypatch, mode="partial"):
    recipe, reg, binding, employee = site
    seed = sample_case(5, None)
    profiles = seed["profiles"]
    registry = seed["registry"]
    reg.update(room_id=1, actor="employee", thread="thread")
    binding.update(actor=reg["actor"], thread=reg["thread"])
    turn = {
        **{k: reg[k] for k in ("actor", "thread")},
        "sent_at": seed["turns"][0]["sent_at"],
        "message": "employee-turn",
    }
    employee["observed_at"] = profiles[0]["observed_at"]
    changed = profiles[1]["collections"]["nodes"]
    for enroll, row, b, c, r in zip(
        reg["read_nodes"],
        employee["devices"],
        profiles[0]["collections"]["nodes"],
        changed,
        profiles[2]["collections"]["nodes"],
        strict=True,
    ):
        enroll.update(room_id=1, product_type=b["product_type"])
        row["product_type"] = b["product_type"]
        state = b["state"]
        if "power" in state:
            state["power"] = mode == "full" or mode == "partial" and b is profiles[0]["collections"]["nodes"][0]
        elif "position_percent" in state:
            state["target_position_percent"] = state["position_percent"] = 50 if mode == "none" else 75
        elif "channel_power" in state:
            state["channel_power"] = {
                n: mode == "full" or mode == "partial" and enroll["node_id"] == 6 for n in state["channel_power"]
            }
        row["state"] = deepcopy(state)
        c["state"] = deepcopy(state)
        r["state"] = deepcopy(state)
    plan = check.prepare(recipe, reg, binding, employee)
    binding["registered_scenes"] = [{**recipe, "description": "Fixture", "revision": plan["revision"]}]
    registered = dict(
        scene_id=recipe["id"],
        name=recipe["name"],
        targets=len(plan["members"]),
        plan_revision=plan["revision"],
        catalog_revision=check.catalog(binding)["revision"],
    )
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    with room_batch.database() as db:
        code = room_batch.start_confirmed(db, binding, turn["message"], {"scene": registered})
        count = 0
        for i, (m, initial) in enumerate(zip(plan["members"], plan["observations"], strict=True)):
            label, node, prop, ch, goal = (m[k] for k in ("label", "node_id", "property", "channel", "goal"))
            if initial == goal:
                continue
            count += 1
            end = changed[node - 1]["state"]
            if prop == "power":
                end[prop] = goal
                fields = dict(
                    status="power_observed",
                    requested_power=goal,
                    power_after=goal,
                    model_action="turn_off",
                    lamp_name=label,
                    target_handle=employee["lamp_bindings"][label].get("target_handle"),
                )
            else:
                if prop == "channel_power":
                    end[prop][str(ch)] = goal
                else:
                    end[prop] = end["target_position_percent"] = goal
                fields = check.receipt_fields(label, prop, ch, initial, goal)
            room_batch.insert_item(
                db,
                code,
                i,
                dict(
                    message=room_batch.child_id(code, i),
                    environment="office",
                    executed=True,
                    gateway_ack=True,
                    **fields,
                ),
            )
        report = dict(
            status="verified",
            targets=15,
            at_goal=15,
            complete=True,
            other_properties_unchanged=True,
            initially_at_goal=15 - count,
            verified_writes=count,
        )
        turn["office_scene"] = report
        db.execute(
            "UPDATE batches SET created=?,plan=?,state='verified' WHERE code=?",
            (
                datetime.fromisoformat(turn["sent_at"]).timestamp(),
                json.dumps({"scene": registered, "report": report}),
                code,
            ),
        )
    db.close()
    return [profiles, employee, turn, binding, reg, registry, recipe["id"]], code


@pytest.mark.parametrize("mode,writes", [("full", 15), ("partial", 3), ("none", 0)])
def test_scene_files_and_readonly_ledger(site, tmp_path, monkeypatch, mode, writes, capsys):
    args, _ = evidence(site, tmp_path, monkeypatch, mode)
    profiles, employee, turn, binding, reg, registry, scene = args
    paths = {}
    for name, data in zip(
        (
            "before",
            "changed",
            "restored",
            "employee-before",
            "employee-turn",
            "binding",
            "registration",
            "registry",
        ),
        [*profiles, employee, turn, binding, reg, registry],
        strict=True,
    ):
        paths[name] = tmp_path / (name + ".private.json")
        paths[name].write_text(json.dumps(data), encoding="utf-8")
    argv = [
        "check",
        str(tmp_path),
        "--scene-id",
        scene,
        "--ledger",
        str(tmp_path / "LocalDecisionModels/office-room-batches.sqlite3"),
    ]
    for name in ("binding", "registration", "registry"):
        argv.extend(["--" + name, str(paths[name])])
    monkeypatch.setattr(check.sys, "argv", argv)
    assert check.main() == 0
    out = json.loads(capsys.readouterr().out)
    assert out["targets"] == 15 and out["verified_writes"] == writes and out["devices"] == 13
    assert out["status"] == ("scene_change_and_restore_verified" if writes else "already_at_goal_no_writes")
    monkeypatch.setattr(check.sys, "argv", argv[:4] + ["--baseline-only"] + argv[6:])
    assert check.main() == 0
    preflight = json.loads(capsys.readouterr().out)
    assert preflight["status"] == "matching_baselines_only" and preflight["expected_changes"] == writes


def test_independent_scan_discovers_one_more_channel_than_both_registrations(site, tmp_path, monkeypatch):
    args, _ = evidence(site, tmp_path, monkeypatch)
    profiles, employee, _, binding, registration, registry, scene = args
    profiles[0]["collections"]["nodes"][5]["state"]["channel_power"]["2"] = False
    with pytest.raises(check.IncompleteObservation, match="independently_discovered_members"):
        check.baseline(check.room_snapshot(profiles[0]), employee, binding, registration, registry, scene)


@pytest.mark.parametrize(
    "failure",
    [
        "wrong_actor",
        "wrong_turn",
        "old_baseline",
        "late_submission",
        "lost_ack",
        "fixture",
        "label",
        "child_id",
        "unknown_child",
        "lost_child",
        "web_preview",
        "web_type",
        "not_arrived",
        "sibling_changed",
        "incomplete_restore",
        "moving_before",
        "other_gateway",
        "incomplete_registration",
        "other_revision",
        "partial_report",
    ],
)
def test_refuse_incomplete_or_mismatched_evidence(site, tmp_path, monkeypatch, failure):
    args, code = evidence(site, tmp_path, monkeypatch)
    profiles, employee, turn, binding, reg, registry, scene = args
    first, changed, restored = [p["collections"]["nodes"] for p in profiles]
    db = sqlite3.connect(tmp_path / "LocalDecisionModels/office-room-batches.sqlite3")
    try:
        if failure == "wrong_actor":
            turn["actor"] += "2"
        elif failure == "wrong_turn":
            turn["message"] += "2"
        elif failure == "old_baseline":
            profiles[0]["observed_at"] = "2025-12-31T10:04:00+00:00"
        elif failure == "late_submission":
            turn["sent_at"] = profiles[2]["observed_at"]
        elif failure in ("lost_ack", "fixture", "label", "child_id"):
            receipt = json.loads(
                db.execute("SELECT data FROM batch_items WHERE code=? AND seq=0", (code,)).fetchone()[0]
            )
            field, value = {
                "lost_ack": ("gateway_ack", False),
                "fixture": ("environment", "fixture"),
                "label": ("lamp_name", "another lamp"),
                "child_id": ("message", "other turn"),
            }[failure]
            receipt[field] = value
            db.execute("UPDATE batch_items SET data=? WHERE code=? AND seq=0", (json.dumps(receipt), code))
        elif failure == "unknown_child":
            room_batch.insert_item(db, code, 2, {})
        elif failure == "lost_child":
            db.execute("DELETE FROM batch_items WHERE code=? AND seq=0", (code,))
        elif failure == "web_preview":
            turn["office_scene"]["complete"] = False
        elif failure == "web_type":
            turn["office_scene"]["complete"] = 1
        elif failure == "not_arrived":
            changed[4]["state"]["position_percent"] = 67
        elif failure == "sibling_changed":
            changed[2]["state"]["brightness_percent"] = 2
        elif failure == "incomplete_restore":
            restored[5]["state"]["channel_power"]["1"] = False
        elif failure == "moving_before":
            first[4]["state"]["target_position_percent"] = 30
            restored[4]["state"]["target_position_percent"] = 30
        elif failure == "other_gateway":
            registry["gateways"]["fixture"]["connection_id"] = "0" * 32
        elif failure == "incomplete_registration":
            del reg["read_nodes"][-1]
        elif failure == "other_revision":
            binding["registered_scenes"][0]["description"] += " updated"
        else:
            db.execute("UPDATE batches SET state='requires_review' WHERE code=?", (code,))
        with pytest.raises(check.IncompleteObservation):
            check.verify(*args, db)
    finally:
        db.close()
