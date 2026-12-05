import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from ldm.home_profile import build_home_profile
from ldm.home_setup import room_setup


@pytest.mark.parametrize("scenario,passes", [
    ("brightness", True), ("color_temperature", True), ("panel", True), ("relay", True),
    ("other_contact_changed", False), ("other_light_changed", False), ("curtain_moved", False),
    ("not_restored", False), ("wrong_connection", False), ("wrong_room", False),
    ("partial_inventory", False), ("offline_relay", False), ("reused_message", False),
    ("early_observation", False), ("old_receipt", False), ("wrong_model_action", False),
    ("no_ack", False), ("wrong_receipt_type", False), ("fixture_response", False),
])
def test_independent_property_receipts(tmp_path, scenario, passes):
    conn, room = "d" * 32, 4
    def device(node, kind, params):
        return {"id": node, "nt": 2, "roomid": room, "pt": kind, "o": True, "params": params}
    nodes = [
        device(11, 3, {"p": True, "ct": 4000, "l": 40}), device(12, 3, {"p": False, "ct": 4200, "l": 60}),
        device(13, 13, {"1-sp": True, "0-blp": False}),
        device(14, 7, {"1-p": True, "2-p": False, "0-blp": False}),
        device(15, 6, {"cp": 0, "tp": 0, "rs": 1}), device(16, 138, {"mv": True, "lux": 100}),
    ]
    wire, prop, node, initial, goal, apply, restore = {
        "color_temperature": ("ct", "color_temperature_kelvin", 0, 4000, 4200, "cooler", "warmer"),
        "panel": ("0-blp", "backlight_on", 2, False, True, "backlight_on", "backlight_off"),
        "relay": ("0-blp", "backlight_on", 3, False, True, "backlight_on", "backlight_off"),
    }.get(scenario, ("l", "brightness_percent", 0, 40, 50, "brighten", "dim"))
    def save(name, obj):
        (tmp_path / (name + ".private.json")).write_text(json.dumps(obj), encoding="utf-8")
    def stamp(s):
        return f"2026-01-01T01:00:0{s}+00:00"
    for idx, phase in enumerate(("before", "toggled", "restored")):
        snap = copy.deepcopy(nodes)
        snap[-1]["params"].update(mv=idx == 0, lux=idx * 100)
        if idx == 1 or (idx == 2 and scenario == "not_restored"):
            snap[node]["params"][wire] = goal
        if idx == 1:
            if scenario == "other_contact_changed":
                snap[3]["params"]["2-p"] = True
            if scenario == "other_light_changed":
                snap[1]["params"]["l"] = 55
            if scenario == "curtain_moved":
                snap[4]["params"].update(cp=5, tp=5)
            if scenario == "offline_relay":
                snap[3]["o"] = False
        profile = build_home_profile({"nodes": snap}, conn, stamp(idx * 2))
        profile["mosswork_setup"] = room_setup(profile, snap, {})
        save(phase, profile)
    enrolled = profile["mosswork_setup"]["rooms"][0]["read_nodes"]
    label = next(row["label"] for row in enrolled if row["node_id"] == nodes[node]["id"])
    if scenario == "partial_inventory":
        enrolled.pop()
    if scenario == "wrong_room":
        enrolled[0]["room_id"] += 1
    save("registration", {"gateway_identity": "fixture-gateway", "read_nodes": enrolled})
    save("registry", {"version": 1, "gateways": {"fixture-gateway": {
        "connection_id": "a" * 32 if scenario == "wrong_connection" else conn}}})
    for i, (start, end, action, name) in enumerate(((initial, goal, apply, "apply"), (goal, initial, restore, "restore"))):
        receipt = dict(message=str(i), status="property_observed", environment="office", executed=True,
                       gateway_ack=True, other_properties_unchanged=True, label=label, property=prop,
                       property_before=start, property_after=end, requested_value=end, model_action=action)
        if scenario == "reused_message":
            receipt["message"] = "same"
        if scenario == "no_ack":
            receipt["gateway_ack"] = None
        if scenario == "wrong_receipt_type":
            receipt["property_after"] = float(end)
        if scenario == "fixture_response":
            receipt["environment"] = "fixture"
        if scenario == "wrong_model_action":
            receipt["model_action"] = "turn_on"
        sent = 1 + 2 * i
        if scenario == "early_observation" and i == 0:
            sent = 3
        if scenario == "old_receipt" and i == 1:
            sent = 0
        save(name + "-receipt", {"sent_at": stamp(sent), "receipt": receipt})
    script = Path(__file__).resolve().parents[1] / "scripts/compare_office_property_turn.py"
    run = subprocess.run([sys.executable, str(script), "check", str(tmp_path),
                          "--registry", str(tmp_path / "registry.private.json"),
                          "--registration", str(tmp_path / "registration.private.json"),
                          "--label", label, "--property", prop, "--value", json.dumps(goal)],
                         text=True, capture_output=True)
    result = json.loads(run.stdout)
    assert (run.returncode == 0) == passes
    assert conn not in run.stdout and "fixture-gateway" not in run.stdout
    if passes:
        assert result["contacts"] == 3 and result["devices"] == 6 and len(result["sample_sha256"]) == 5
    else:
        assert result["status"] == "incomplete"
