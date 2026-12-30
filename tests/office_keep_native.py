"""Opt-in paired middleware study. No staff credentials, deployed servers or physical network."""

import json
import os
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import pytest
from office_power_native import FIELD, _local_service, _read, _runtime, _submit

# Resolve the pinned field package before loading the separate decision modules.
from home_base_office_power import PowerCase, baseline  # isort: skip

pytest_plugins = ["test_absolute_lamp_field"]
counts = Counter()


def _cases():
    from home_base_keep_trial import compare

    raw = Path(os.environ["LDM_KEEP_PATH"]).read_bytes()
    assert sha256(raw).hexdigest() == os.environ["LDM_KEEP_SHA256"]
    seen = set()
    controls = []
    for record, first, second, pair, ordinary, blind in json.loads(raw):
        trial = compare(record, first, second, pair, ordinary, blind)
        turn = first["plan"]["request_binding"]
        assert turn not in seen
        seen.add(turn)
        assert trial.reason in ("agreed", "stopped", "blind_declined")
        for arm in ("original", "candidate"):
            row = dict(
                text=record["text"],
                message=pair[0]["request_id"],
                first=first["plan"],
                second=second["plan"],
                pair=pair,
                ordinary=ordinary if arm == "original" else None,
                blind=blind if arm == "candidate" else None,
                arm=arm,
                expected=trial.confirmed or None,
            )
            yield row
            if arm == "candidate" and trial.agreed and not controls:
                # Fault injection is reported separately from all measured model outputs.
                changed = deepcopy(blind)
                changed[1]["target"] = trial.keep[0]
                assert compare(record, first, second, pair, ordinary, changed).reason == "blind_declined"
                controls.append(dict(row, blind=changed, expected=None, fault="blind_disagreement"))
                later = deepcopy(second)
                later.update(explicit_preserve=[])
                later["plan"].update(route="stop", steps=[], preserve=[])
                assert compare(record, first, later, pair, ordinary, blind).reason == "confirmation_changed"
                controls.append(dict(row, second=later["plan"], expected=None, fault="late_stop"))
    assert seen
    yield from controls


@pytest.fixture(scope="module")
def client():
    with _runtime("office_keep_web.py") as send:
        yield send
    if counts["completed"] == len(cases):
        print(json.dumps(dict(evidence="isolated_replay", physical_commands_sent=0, counts=counts)))


cases = list(_cases())


@pytest.mark.parametrize("row", cases, ids=[str(i) + "-" + r["arm"] for i, r in enumerate(cases)])
def test_middleware(lamp_group, row, tmp_path, client, monkeypatch, request):
    from test_absolute_lamp_field import __file__ as fixture_file

    assert Path(fixture_file).resolve() == FIELD / "tests" / "test_absolute_lamp_field.py"
    gateway, lamps, payload, _, legacy, _ = lamp_group
    assert gateway.address[0] == "127.0.0.1" and legacy.config["environment"] == "fixture"
    for node, (name, power, level, color) in zip(lamps, baseline(), strict=True):
        node.update(n=name, params=dict(p=power, l=level, ct=color))
    ids = {n["n"]: n["id"] for n in lamps}
    handles = {m["name"]: m["handle"] for m in payload("fixture-map", False)["advice"]["members"]}
    packets = []
    original = gateway.respond

    def capture(query):
        if query["method"] == "gateway_set.prop":
            packets.append(deepcopy(query["nodes"]))
        return original(query)

    monkeypatch.setattr(gateway, "respond", capture)
    before = _read(gateway, ids)
    PowerCase("fixture").check(before, finished=False)
    # The release's signed baseline protocol needs its resident worker, even in simulation.
    # Its own baseline_bridge fixture pins both service and gateway to ephemeral localhost.
    server, config, mock, _ = request.getfixturevalue("baseline_bridge")
    assert mock is gateway and server.server_address[0] == "127.0.0.1"
    assert server.auth == b"Bearer test-service" and config["environment"] == "office"
    stimulus = {k: v for k, v in row.items() if k not in ("expected", "fault")}
    answer = client(dict(stimulus, before=before, port=server.server_port, handles=handles))
    for _ in range(2):
        if answer != {"sample": True}:
            break
        answer = client(_read(gateway, ids))
    assert "calls" in answer
    arm = row["arm"]
    calls = ["sample", "first"]
    expected = None
    study_only = False
    if row["first"]["route"] == "write":
        calls.extend(["pair", "ordinary" if arm == "original" else "blind"])
        if arm == "original":
            vote = row["ordinary"][1]["review"]
            study_only = bool(vote and "待确认目标" in row["ordinary"][1]["evidence"]["9B"])
            if study_only:
                calls.append("study_only")
            if vote and not study_only:
                expected = (vote["target"], vote["power"])
        else:
            expected = row["expected"]
        if expected or row.get("fault") == "late_stop":
            calls.extend(["sample", "second"])
    assert answer["calls"] == calls, answer["summary"][:90]
    after = _read(gateway, ids)
    if expected:
        name, goal = expected
        assert (
            row["first"]["steps"]
            == row["second"]["steps"]
            == [{"device": name, "operation": "on" if goal else "off"}]
        )
        assert row["first"]["preserve"] == row["second"]["preserve"] and name not in row["first"]["preserve"]
        receipt = answer["receipt"]
        assert receipt, answer["summary"][:90]
        assert receipt["environment"] == config["environment"] and receipt["message"] == row["message"]
        assert receipt["lamp_name"] == name and receipt.get("target_handle") == handles[name]
        assert receipt["requested_power"] is receipt["power_after"] is goal
        assert receipt["executed"] is receipt["gateway_ack"] is True
        assert receipt["status"] == "power_observed"
        PowerCase("power_keep", (expected,)).check(after, finished=True)
        assert len(packets) == 1
        with _local_service(gateway, legacy, tmp_path / "restore.json") as restore_port:
            _submit(
                client,
                restore_port,
                handles,
                "恢复模拟房间电源",
                row["message"] + "-restore",
                0,
                ((name, before[name][0]),),
                after,
            )
        for packet, target in zip(packets, (goal, before[name][0]), strict=True):
            (node,) = packet
            assert (
                node["nt"] == 2
                and node["id"] == ids[name]
                and set(node["set"]) == {"p"}
                and node["set"]["p"] is target
            )
        outcome = "restored"
    else:
        assert answer["receipt"] is None and not packets and before == after
        if row["first"]["route"] == "stop":
            assert "保持设备现状" in answer["summary"]
            outcome = "stopped"
        elif row.get("fault") == "late_stop":
            assert "最新房间评分未确认" in answer["summary"]
            outcome = "late_stop"
        elif study_only:
            assert "无法核实本次单灯计划" in answer["summary"]
            outcome = "study_only"
        else:
            assert "未通过单灯复核" in answer["summary"]
            outcome = "declined"
    assert gateway.mock_commands_sent == len(packets) == (2 if expected else 0)
    PowerCase("fixture").check(_read(gateway, ids), finished=False)
    counts["fault_" + row["fault"] if "fault" in row else arm + "_" + outcome] += 1
    counts["completed"] += 1
