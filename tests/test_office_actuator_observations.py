"""Independent, synthetic 13-device room samples and employee receipt contracts."""

import importlib
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from ldm.home_profile import build_home_profile
from ldm.home_setup import room_setup

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
compare = importlib.import_module("compare_office_property_turn")

CONTACTS = [(node, channel) for node, count in ((6, 1), (7, 1), (8, 2), (9, 2), (10, 2), (11, 2))
            for channel in range(1, count + 1)]


def sample_case(node, channel):
    data = [(3, {"p": True, "ct": 4000, "l": 50}) for _ in range(4)]
    data.append((6, {"cp": 0, "tp": 0, "rs": 1}))
    for kind, count in ((13, 1), (13, 1), (13, 2), (13, 2), (7, 2), (7, 2)):
        suffix = "sp" if kind == 13 else "p"
        data.append((kind, {"0-blp": True, **{f"{n}-{suffix}": n == 2 for n in range(1, count + 1)}}))
    data.extend([(138, {"mv": False, "lux": 100}), (138, {"mv": False, "lux": 150})])
    nodes = [dict(id=i, pt=kind, roomid=1, nt=2, o=True, params=params) for i, (kind, params) in enumerate(data, 1)]
    connection = "c" * 32
    stamps = [f"2026-01-01T10:04:0{i}+00:00" for i in range(5)]
    changed = deepcopy(nodes)
    if channel is None:
        prop, initial, goal = "position_percent", 0, 5
        changed[node - 1]["params"].update(cp=goal, tp=goal)
    else:
        wire = f"{channel}-{'p' if nodes[node - 1]['pt'] == 7 else 'sp'}"
        initial = nodes[node - 1]["params"][wire]
        prop, goal = "channel_power", not initial
        changed[node - 1]["params"][wire] = goal
    profiles = []
    for current, stamp in zip((nodes, changed, nodes), stamps[::2], strict=True):
        profile = build_home_profile({"nodes": current}, connection, stamp)
        profile["mosswork_setup"] = room_setup(profile, current, {})
        profiles.append(profile)
    registration = dict(gateway_identity="fixture", read_nodes=profiles[0]["mosswork_setup"]["rooms"][0]["read_nodes"])
    label = next(r["label"] for r in registration["read_nodes"] if r["node_id"] == node)
    turns = []
    for i, (start, end) in enumerate(((initial, goal), (goal, initial))):
        receipt = dict(environment="office", executed=True, gateway_ack=True, message=f"synthetic-{i}")
        if channel is None:
            receipt.update(status="position_observed", model_action="set_position", position_before=start,
                           requested_position=end, position_after=end, target_after=end)
        else:
            receipt.update(status="contact_observed", model_action="close_contact" if end else "open_contact",
                           label=label, channel=channel, requested_closed=end, contact_before=start,
                           contact_after=end, other_contacts_unchanged=True)
        turns.append(dict(sent_at=stamps[1 + 2 * i], receipt=receipt))
    return dict(profiles=profiles, turns=turns, registration=registration,
                registry={"gateways": {"fixture": {"connection_id": connection}}},
                label=label, prop=prop, goal=goal, channel=channel)


@pytest.mark.parametrize("node,channel", [*CONTACTS, (5, None)])
def test_each_contact_and_curtain_returns_to_baseline(tmp_path, node, channel):
    case = sample_case(node, channel)
    names = ["before", "toggled", "restored", "apply-receipt", "restore-receipt", "registration", "registry"]
    records = [*case["profiles"], *case["turns"], case["registration"], case["registry"]]
    for name, record in zip(names, records, strict=True):
        (tmp_path / f"{name}.private.json").write_text(json.dumps(record), encoding="utf-8")
    command = [sys.executable, compare.__file__, "check", str(tmp_path),
               "--registration", str(tmp_path / "registration.private.json"),
               "--registry", str(tmp_path / "registry.private.json"), "--label", case["label"],
               "--property", case["prop"], "--value", json.dumps(case["goal"])]
    if channel is not None:
        command.extend(["--channel", str(channel)])
    result = json.loads(subprocess.check_output(command, text=True))
    assert result["status"] == "independent_snapshots_match_employee_receipts"
    assert (result["devices"], result["contacts"], result["curtains"]) == (13, 10, 1)
    assert set(result["sample_sha256"]) == set(names[:5])


@pytest.mark.parametrize("problem", [
    "wrong_channel", "channel_missing", "boolean_as_channel", "preview", "no_ack", "sibling",
    "held_state", "restore_failed", "old_sample", "curtain_still_moving", "curtain_echo_only",
    "curtain_bad_receipt", "curtain_wrong_label", "curtain_channel",
])
def test_rejects_unconfirmed_actuator_turn(problem):
    curtain = problem.startswith("curtain")
    case = sample_case(5 if curtain else 8, None if curtain else 2)
    before, changed, restored = [profile["collections"]["nodes"] for profile in case["profiles"]]
    first = case["turns"][0]["receipt"]
    if problem == "wrong_channel":
        first["channel"] = 1
    elif problem == "channel_missing":
        case["channel"] = 3
    elif problem == "boolean_as_channel":
        case["channel"] = True
    elif problem == "preview":
        first["executed"] = False
    elif problem == "no_ack":
        first["gateway_ack"] = None
    elif problem == "sibling":
        changed[7]["state"]["channel_power"]["1"] = True
    elif problem == "held_state":
        case["goal"] = before[7]["state"]["channel_power"]["2"]
    elif problem == "restore_failed":
        restored[7]["state"]["channel_power"]["2"] = case["goal"]
    elif problem == "old_sample":
        case["turns"][0]["sent_at"] = case["profiles"][2]["observed_at"]
    elif problem == "curtain_still_moving":
        before[4]["state"]["target_position_percent"] = 10
    elif problem == "curtain_echo_only":
        changed[4]["state"]["position_percent"] = 0
    elif problem == "curtain_bad_receipt":
        first["position_after"] = 0
    elif problem == "curtain_wrong_label":
        case["label"] = case["registration"]["read_nodes"][0]["label"]
    else:
        case["channel"] = 1
    with pytest.raises(compare.IncompleteObservation):
        compare.verify(**case)


def test_curtain_receipt_without_identity_requires_a_single_motor():
    case = sample_case(5, None)
    for profile in case["profiles"]:
        rows = profile["mosswork_setup"]["rooms"][0]["read_nodes"]
        motor = next(row for row in rows if row["product_type"] == 6)
        rows.append({**motor, "node_id": 14, "label": "second motor"})
        devices = profile["collections"]["nodes"]
        original = next(row for row in devices if row["product_type"] == 6)
        devices.append({**original, "ref": f"{profile['connection_id']}/2/14"})
    with pytest.raises(compare.IncompleteObservation, match="expected_one_settled_curtain"):
        compare.verify(**case)
