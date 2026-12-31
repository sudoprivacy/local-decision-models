"""Opt-in R966 integration suite. Use only the synthetic 13-node catalog.

Only the original top-level decisions are archived 9B answers. Member votes,
identity, recipes and actuator behavior are test data. No external listeners.
"""

import importlib
import json
import os
import subprocess
import sys
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parents[1]
PLUGIN = Path(os.environ["LDM_PLUGIN_ROOT"]).resolve()
FIELD = Path(os.environ["LDM_FIELD_ROOT"]).resolve()


def _check(root, commit):
    def git(*args):
        return subprocess.check_output(["git", "-C", root, *args], text=True).strip()

    if git("rev-parse", "HEAD") != commit or git("status", "--porcelain"):
        raise RuntimeError("expected_clean_release")


_check(FIELD, "7fa1e7d8d5e3ef22a86c0c829a87808f9965b860")
_check(PLUGIN, "fd3cab8479cde8bc5d1d2cff953201d9fe2b9876")
sys.path[:0] = [
    str(BASE / "tests"),
    str(FIELD / "src"),
    str(FIELD / "scripts"),
    str(PLUGIN / "plugins"),
    str(BASE / "scripts"),
]
ldm = importlib.import_module("ldm")
ldm.__path__.append(str(BASE / "src/ldm"))
collective = importlib.import_module("home_base_collective_session")
lamps = importlib.import_module("home_base_lamp_session")
office = importlib.import_module("home_base_office_room")
service = importlib.import_module("home_base_room_service")
status = importlib.import_module("site_lamp_status")
prepare = importlib.import_module("home_base_prepare")
private_path, sha = prepare.private_path, prepare.sha
mock = importlib.import_module("ldm.home_mock")
protocol = importlib.import_module("ldm.yeelight")
bench = importlib.import_module("office_collective_bench")
scene = importlib.import_module("office-lamp.room_scene")
batch, planner = scene.room_batch, scene.planner
for root, modules in (
    (BASE, (collective, lamps, office, service, prepare, bench)),
    (FIELD, (ldm, mock, protocol, status)),
    (PLUGIN, (scene, batch, planner)),
):
    if any(not Path(module.__file__).resolve().is_relative_to(root) for module in modules):
        raise RuntimeError("unexpected_release_module")
FLAGS = dict(registered_names=True, lamp_sets=True, room_options=True)


def _pinned(name):
    path = private_path(Path(os.environ[name]))
    assert path.is_file() and not path.is_symlink() and path.stat().st_size <= 1048576
    data = path.read_bytes()
    assert sha(data) == os.environ[name + "_SHA256"]
    return data


@pytest.fixture(scope="module")
def suite():
    source = private_path(Path(os.environ["LDM_ROOM_CATALOG"]))
    pin = os.environ["LDM_ROOM_CATALOG_SHA256"]
    kit = os.environ["LDM_ROOM_KIT_SHA256"]
    doc = service.catalog(source, pin)
    turns = json.loads(_pinned("LDM_ROOM_TURNS"))
    pairs = []
    ids = set()
    for index, raw in enumerate(_pinned("LDM_ROOM_RECEIPTS").splitlines()):
        ordinal, request, reply, _ = json.loads(raw, object_pairs_hook=service.wire._unique)
        assert ordinal == index and request["id"] not in ids
        ids.add(request["id"])
        assert request == dict(service.packet(kit, pin, turns[index], **FLAGS), id=request["id"])
        service.unpack(request, reply)
        pairs.append((request, reply, turns[index]))
    assert len(pairs) == len(turns) == 24
    opts = dict(source=source, catalog_pin=pin, kit_pin=kit, room=doc["room"], **FLAGS)
    return doc, opts, pairs


@pytest.fixture
def site(suite):
    with bench.room(suite) as data:
        yield data


def test_archived_coverage(site, suite):
    _, opts, pairs = suite
    seen = {}
    for mask in (0, 15):
        site.change({i: {"p": bool(mask)} for i in site.lights})
        # Provide both preconditions for the single-endpoint cases.
        for n in site.gw.nodes:
            if n["pt"] in (7, 13):
                for k in n["params"]:
                    n["params"][k] = bool(mask)
        for i, pair in enumerate(pairs):
            sample = site.read()
            now = datetime.now(UTC)
            single = office.project_session(*pair, sample, now=now, **opts)
            named = lamps.project(*pair, sample, now=now, **opts)
            result = site.select(i, sample)
            if result:
                assert i in (13, 14)
                assert result["target"] == {13: "scene", 14: "group"}[i]
                assert single is None and not named.goals
            if single or named.changes or result:
                seen[i] = True
    assert set(seen) == set(range(4, 21)) - {9}
    assert pairs[9][1]["plan"]["steps"][0]["operation"] == "halt"
    assert site.gw.mock_commands_sent == 2  # only the two explicit fixture seeds


@pytest.mark.parametrize("mask", range(16))
def test_all_lamps(site, suite, mask):
    text = suite[2][14][2]
    site.change({n: {"p": bool((mask >> i) & 1)} for i, n in enumerate(site.lights)})
    initial = site.snapshot()
    start = site.gw.mock_commands_sent

    def verify():
        snap = site.read()
        result = site.select(14, snap)
        assert result["action"] == "turn_off"
        assert not batch.scope_issue(result, snap, text)
        assert not planner.device_scope_issue(planner.catalog(site.policy), text, result)
        members = batch.members(result, snap, site.policy)
        rows = {r["label"]: r for r in snap["devices"]}
        refs = [
            batch.lamp_reference(rows[m["label"]], snap["lamp_bindings"][m["name"]], site.policy)
            for m in members
        ]
        assert len(set(refs)) == 4
        return members, refs, batch.at_goal_count(dict(result, members=members), rows)

    members, handles, count = verify()
    assert count == 4 - mask.bit_count()
    targets = [site.labels[m["label"]] for m in members]
    assert set(targets) == set(site.lights)
    site.change({n: {"p": False} for n in targets if initial[n]["p"]})
    assert site.gw.mock_commands_sent - start == int(bool(mask))
    expected = deepcopy(initial)
    for n in site.lights:
        expected[n]["p"] = False
    assert site.snapshot() == expected
    assert verify() == (members, handles, 4)
    site.restore(initial)


def _synthetic_votes(frame):
    actions = {"power": "turn_off", "position_percent": "position", "channel_power": "open_contact"}
    return dict(
        mode="advice",
        model="home-decision-9b",
        executed=False,
        revision=frame["revision"],
        scene_id=frame["scene"]["id"],
        observed_at=frame["observed_at"],
        inference_ms=0,
        steps=[dict(s, action=actions[s["property"]]) for s in frame["steps"]],
    )


@pytest.mark.parametrize(
    "fault,expected,writes",
    [
        ("normal", "verified", 15),
        ("already", "verified", 0),
        ("bad_vote", "held", 0),
        ("missing_ack", "requires_review", 1),
        ("other_changed", "readback_mismatch", 15),
        ("changed_registration", "held", 0),
    ],
)
def test_registered_scene(site, suite, fault, expected, writes):
    raw = suite[2][13][2]

    if fault == "already":
        seed = bench._goals(site, site.snapshot())
        with site.gw.lock:
            for node in site.gw.nodes:
                node["params"] = seed[node["id"]]
    initial = site.snapshot()
    sample = site.read()
    nomination = site.select(13, sample)
    assert nomination["scene_id"] == "test-0"
    assert planner.scene_scope_issue(site.policy["registered_scenes"][0]["name"], raw, sample) is None
    offer, selection = scene.offer_and_frame(site.policy, sample, nomination)
    assert offer["targets"] == 15 and len(selection.frame["steps"]) == (0 if fault == "already" else 15)
    if fault == "changed_registration":
        site.policy["registered_scenes"][0]["steps"][0]["goal"] = True

    def score(frame):
        answer = _synthetic_votes(frame)
        if fault == "bad_vote":
            answer["steps"][-1]["action"] = "keep"
        return answer

    def write(child, snapshot, member, vote):
        assert vote["target"] == member["label"]
        receipt = bench._mock_write(site, child, member)
        if fault == "missing_ack":
            receipt["gateway_ack"] = None
        if fault == "other_changed" and site.gw.mock_commands_sent == 1:
            site.change({site.lights[0]: {"l": 46}})
        return receipt

    def fresh(sample):
        age = datetime.now(UTC) - datetime.fromisoformat(sample["observed_at"])
        return 0 <= age.total_seconds() <= 5

    def replay():
        return scene.run(
            site.policy,
            "synthetic-message",
            offer,
            raw=raw,
            read=site.read,
            fresh=fresh,
            score=score,
            write=write,
            selection=selection,
        )

    result = replay()
    assert result["status"] == expected and result["complete"] is (expected == "verified")
    assert site.gw.mock_commands_sent == writes + int(fault == "other_changed")
    assert result["verified_writes"] == (0 if fault == "missing_ack" else writes)
    if expected == "verified":
        assert result["at_goal"] == 15 and site.snapshot() == bench._goals(site, initial)
    if fault == "other_changed":
        assert result["at_goal"] == 15 and not result["other_properties_unchanged"]
    if fault == "missing_ack":
        assert result["at_goal"] == 1
    count = site.gw.mock_commands_sent
    assert replay() == result and site.gw.mock_commands_sent == count
    site.restore(initial)


@pytest.mark.parametrize("changes", [0, 1, 15])
def test_disposable_scene_runner(suite, changes):
    doc, opts, pairs = suite
    req, answer, text = pairs[13]

    def ask(original):
        assert original == text
        return req, answer

    report = bench.exercise(
        doc, opts, text, ask=ask, assess=lambda _, frame: _synthetic_votes(frame), changes=changes
    )
    assert report["complete"] and report["observed"] and report["unchanged"] and report["restored"]
    assert report["at_goal"] == 15 and report["verified_writes"] == report["packets"] == changes
    assert report["replay_packets"] == report["physical_commands"] == 0
    assert bool(report["scores_ms"]) == bool(changes)


@pytest.mark.parametrize("values", [[0.5, 0.5], [1.0], [1, True], [1.1, -0.1], [0, 0.99], [float("nan"), 1]])
def test_member_advice_refuses_bad_votes(values):
    class Protocol:
        @staticmethod
        def validate_scene_steps(frame):
            assert len(frame["steps"]) == 1

        @staticmethod
        def scene_step_options(text, frame):
            return [({"text": text}, "Question", {"keep": "Keep", "turn_off": "Off"})]

    with pytest.raises(ValueError):
        bench.member_advice(Protocol, lambda _: ([values], 1), "fixture", {"steps": [{}]})
