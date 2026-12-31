"""Opt-in isolated release replay of two pinned passes through a local room session.

All usernames, registrations, control keys, states and LAN endpoints are test
fixtures. The private input contains the actual request/answer pairs, no labels.
"""

import json
import os
from collections import Counter
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path

import pytest
from office_power_native import exercise_power
from office_power_native import web_client as web_client

# The release loader first checks both roots and extends ldm.__path__.
# isort: split
import home_base_lamp_session as lamps
import home_base_room_service as service
from home_base_mixed import stages
from home_base_office_power import PowerCase, baseline
from home_base_prepare import private_path, sha
from office_mixed_native import exercise_mixed

from ldm.mentor.nine_wire import LAMPS

pytest_plugins = ["test_absolute_lamp_field"]
counts = Counter()
power = Counter()
mixed = Counter()


def _fixture():
    path = Path(os.environ["LDM_LAMP_TURNS"])
    private_path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("invalid_session_fixture")
    raw = path.read_bytes()
    if sha(raw) != os.environ["LDM_LAMP_TURNS_SHA256"]:
        raise ValueError("fixture_digest_mismatch")
    pairs = json.loads(raw, object_pairs_hook=service.wire._unique)
    if type(pairs) is not list or not pairs:
        raise ValueError("empty_fixture")
    return pairs


def _experiments(pairs, initial):
    source = Path(os.environ["LDM_LAMP_CATALOG"])
    catalog_pin = os.environ["LDM_LAMP_CATALOG_SHA256"]
    doc = service.catalog(source, catalog_pin)
    data = deepcopy(doc["snapshot"])
    fixture = {
        n: dict(power=p, brightness_percent=level, color_temperature_kelvin=k) for n, p, level, k in initial
    }
    assert {r.get("display_name"): r["label"] for r in data["devices"] if r["product_type"] == 3} == LAMPS
    for device in data["devices"]:
        if device["product_type"] == 3:
            device.update(online=True, state=fixture[device["display_name"]])
    seen, turns = set(), set()
    for text, first, second in pairs:
        assert text not in turns
        turns.add(text)
        projections = []
        for packet, reply in (first, second):
            assert packet["id"] not in seen
            seen.add(packet["id"])
            now = datetime.now(UTC)
            data["observed_at"] = now.isoformat()
            projections.append(
                lamps.project(
                    packet,
                    reply,
                    text,
                    data,
                    source=source,
                    catalog_pin=catalog_pin,
                    kit_pin=os.environ["LDM_LAMP_KIT_SHA256"],
                    room=doc["room"],
                    now=now,
                    registered_names=True,
                    lamp_sets=True,
                )
            )
        assert projections[0] == projections[1]
        p = projections[0]
        assert first[1]["plan"]["request_binding"] == second[1]["plan"]["request_binding"]
        assert {k: v for k, v in first[1]["plan"].items() if k != "inference_ms"} == {
            k: v for k, v in second[1]["plan"].items() if k != "inference_ms"
        }
        counts[p.status] += 1
        elapsed = first[1]["plan"]["inference_ms"]
        key = first[0]["id"]
        if p.initial:
            assert p.initial == tuple(sorted(initial))
        if p.status != "proposed":
            assert not p.changes
            yield "power", (PowerCase(p.status, before=initial), text, elapsed, key)
            continue
        assert p.changes
        assert not set(p.preserve) & {g.name for g in p.goals}
        if all(g.field == "power" for g in p.goals):
            kind = "power_keep" if p.preserve else "power_pair" if len(p.goals) == 2 else "single"
            goals = tuple((g.name, g.value) for g in p.goals)
            yield "power", (PowerCase(kind, goals, initial), text, elapsed, key)
        else:
            # A new shape must fail this rehearsal, never become a partial submission.
            wire = {"brightness_percent": "l", "power": "p"}
            goals = tuple((g.name, wire[g.field], g.value) for g in p.goals)
            changes = stages(initial, goals).changes
            assert len(changes) == len(p.changes) and any(s.wire == "l" for s in changes)
            experiment = (text, key, elapsed, changes)
            yield "mixed", (experiment, None)
            counts["mixed_" + str(len(changes))] += 1
            if len(changes) == 2:
                for fault in ("before_second", "changed_enrollment", "lost_first", "lost_second"):
                    yield "mixed", (experiment, fault)
                    counts["faults"] += 1


def pytest_generate_tests(metafunc):
    if "scenario" in metafunc.fixturenames:
        pairs = _fixture()
        rows = []
        for state in (None, True, False):
            initial = tuple((n, p if state is None else state, level, k) for n, p, level, k in baseline())
            rows.extend((initial, kind, record) for kind, record in _experiments(pairs, initial))
        counts["utterances"] = len(pairs)
        counts["expected"] = len(rows)
        metafunc.parametrize("scenario", rows, ids=[str(i) for i in range(len(rows))])


@pytest.fixture(scope="module", autouse=True)
def aggregate():
    yield
    if not power["failures"] and power["verified"] + mixed["verified"] == counts["expected"]:
        print(
            json.dumps(
                dict(
                    evidence="offline_session_release_replay",
                    physical_commands_sent=0,
                    totals=dict(counts),
                    power=dict(power),
                    mixed=dict(mixed),
                )
            )
        )


def test_replay(lamp_group, scenario, monkeypatch, tmp_path, web_client):
    initial, kind, record = scenario
    if kind == "power":
        exercise_power(lamp_group, record, monkeypatch, tmp_path, web_client, power)
    else:
        assert kind == "mixed"
        exercise_mixed(record, lamp_group, monkeypatch, tmp_path, web_client, mixed, initial=initial)
