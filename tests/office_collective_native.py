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


@pytest.mark.parametrize("mask", [0, 5, 15])
def test_site_counts_only(site, suite, mask):
    review = importlib.import_module("home_base_site_review")
    _, opts, pairs = suite
    opts = {k: v for k, v in opts.items() if k not in FLAGS}
    site.change({n: {"p": bool((mask >> i) & 1)} for i, n in enumerate(site.lights)})
    snap = site.read()
    before = deepcopy((snap, site.policy, site.gw.mock_commands_sent))
    revision = planner.catalog(site.policy)["revision"]

    def check(i):
        return review.review(
            *pairs[i],
            snap,
            policy=site.policy,
            native=scene,
            scene_revision=revision,
            now=datetime.now(UTC),
            **opts,
        )

    assert check(14) == review.Review("all_power", 4, mask.bit_count())
    assert check(13) == review.Review("scene", 15, 11 + mask.bit_count(), scene_approval_matches=False)
    assert check(0) == review.Review("inventory")
    assert check(9) == review.Review("unsupported")
    assert check(15).path == "named_power" and check(15).targets == 2
    assert check(19).targets == check(19).preserve == 1
    assert before == (snap, site.policy, site.gw.mock_commands_sent)
    grant = site.policy["registered_scenes"][0]
    key = planner.direct_approval_key(site.policy, grant["id"], grant["revision"], grant["description"])
    site.policy["direct_scene_approvals"] = {grant["id"]: key}
    assert check(13).scene_approval_matches is True
    site.policy["direct_scene_approvals"][grant["id"]] = "0" * 64
    assert check(13).scene_approval_matches is False
    assert before[2] == site.gw.mock_commands_sent


@pytest.mark.parametrize(
    "fault",
    [
        "revision",
        "actor",
        "group",
        "batch",
        "duplicate",
        "offline",
        "stale",
        "grant",
        "name",
        "recipe",
        "advice",
        "conflict",
    ],
)
def test_site_rejects_changed_scope(site, suite, fault):
    review = importlib.import_module("home_base_site_review")
    _, opts, pairs = suite
    opts = {k: v for k, v in opts.items() if k not in FLAGS}
    snap = site.read()
    revision = planner.catalog(site.policy)["revision"]
    idx = 14
    scene_entry = site.policy["registered_scenes"][0]
    if fault == "revision":
        scene_entry["description"] += "!"
    elif fault == "actor":
        site.policy["actor"] += "!"
    elif fault == "group":
        snap["group_lamp_power"] = False
    elif fault == "batch":
        site.policy["room_batch_control"] = False
    elif fault == "duplicate":
        idx = 4
        additional = [b for b in snap["lamp_bindings"].values() if b.get("target_handle")]
        additional[1]["target_handle"] = additional[0]["target_handle"]
    elif fault == "offline":
        next(r for r in snap["devices"] if r["product_type"] == 3)["online"] = False
    elif fault == "stale":
        snap["observed_at"] = "2000-01-01T00:00:00+00:00"
    elif fault == "grant":
        site.policy["room_lamp_control"] = False
    elif fault == "name":
        scene_entry["name"] += "!"
        revision = planner.catalog(site.policy)["revision"]
    elif fault == "recipe":
        idx = 13
        scene_entry["steps"][0]["goal"] = True
    elif fault == "advice":
        site.policy["room_advice"] = False
    elif fault == "conflict":
        idx = 13
        site.policy["thread"] += "!"
    with pytest.raises(ValueError):
        review.review(
            *pairs[idx],
            snap,
            policy=site.policy,
            native=scene,
            scene_revision=revision,
            now=datetime.now(UTC),
            **opts,
        )
    assert site.gw.mock_commands_sent == 0


@pytest.mark.parametrize("explicit", [False, True])
def test_numbered_family_native_members_with_synthetic_score(suite, tmp_path, explicit):
    """Test native selection and simulated effects, not the quality of the model."""
    review = importlib.import_module("home_base_site_review")
    doc, opts = deepcopy(suite[:2])
    family = ["左书架灯", "右书架灯"] if explicit else ["书架灯1", "书架灯2"]
    path = "selected_power" if explicit else "numbered_power"
    devices = [d for d in doc["snapshot"]["devices"] if d["product_type"] == 3]
    for i, name in zip((0, 2), family, strict=True):
        devices[i]["display_name"] = name
    src = tmp_path / "synthetic.json"
    src.write_bytes(service.encoded(doc))
    pin = sha(src.read_bytes())
    opts.update(source=src, catalog_pin=pin, selected_families=explicit)
    text = "关闭所有书架灯"
    request = service.packet(opts["kit_pin"], pin, text, **FLAGS)
    plan = dict(
        schema="home.turn.experiment.v1",
        route="write",
        mode="advice",
        executed=False,
        request_binding="c" * 64,
        inference_ms=5,
        preserve=[],
        steps=[dict(device=n, operation="off") for n in reversed(family)],
    )
    answer = dict(
        schema=request["schema"],
        plan=plan,
        cloud=False,
        scheduled=False,
        planner_ms=7,
        batches=1,
        scope_batches=1,
        binding=service.wire.digest([request, plan, 7, 1, 1]),
    )
    pair = (request, answer, text)
    with bench.room((doc, opts, [pair])) as data:
        revision = planner.catalog(data.policy)["revision"]

        def count(snap):
            return review.review(
                *pair,
                snap,
                policy=data.policy,
                native=scene,
                scene_revision=revision,
                now=datetime.now(UTC),
                **{k: v for k, v in opts.items() if k not in FLAGS},
            )

        for mask in range(16):
            data.change({n: {"p": bool(mask & (1 << i))} for i, n in enumerate(data.lights)})
            before = data.snapshot()
            snap = data.read()
            start = data.gw.mock_commands_sent
            selected = data.select(0, snap)
            assert selected["action"] == "turn_off"
            if explicit:
                assert selected["group"].startswith("选定灯具/")
                changed = deepcopy(snap)
                next(row for row in changed["devices"] if row["product_type"] == 3)["display_name"] = "已改名"
                with pytest.raises(ValueError, match="inventory"):
                    batch.members(selected, changed, data.policy)
                with pytest.raises(ValueError, match="membership"):
                    batch.members(dict(selected, members=selected["members"][:1]), snap, data.policy)
            else:
                assert selected["group"] == "全部书架灯"
            members = batch.members(selected, snap, data.policy)
            assert [m["name"] for m in members] == family[::-1]
            targets = [data.labels[m["label"]] for m in members]
            assert targets == [data.lights[2], data.lights[0]]
            expected = (mask & 5).bit_count()
            assert count(snap) == review.Review(path, 2, expected)
            assert data.gw.mock_commands_sent == start
            data.change({n: {"p": False} for n in targets if before[n]["p"]})
            assert data.gw.mock_commands_sent == start + int(bool(expected))
            after = deepcopy(before)
            for n in targets:
                after[n]["p"] = False
            assert data.snapshot() == after
            assert count(data.read()) == review.Review(path, 2, 0)
            data.restore(before)
            assert data.snapshot() == before


def _pair_advice(opts, text, steps):
    request = service.packet(opts["kit_pin"], opts["catalog_pin"], text, **FLAGS)
    plan = dict(
        schema="home.turn.experiment.v1",
        mode="advice",
        route="write",
        executed=False,
        request_binding="c" * 64,
        inference_ms=5,
        preserve=[],
        steps=steps,
    )
    answer = dict(
        schema=request["schema"],
        plan=plan,
        cloud=False,
        scheduled=False,
        planner_ms=7,
        batches=1,
        scope_batches=0,
        binding=service.wire.digest([request, plan, 7, 1, 0]),
    )
    return request, answer, text


@pytest.mark.parametrize(
    "fault",
    ["normal", "thread", "duplicate", "position", "lamp", "moving", "pause", "scene", "second_curtain"],
)
def test_native_curtain_review_is_all_or_none(site, suite, fault):
    import home_base_site_review as review

    _, opts, _ = suite
    steps = [dict(device="台灯", operation="off"), dict(device="遮光帘", operation="position", value=50)]
    text = "关闭台灯，把遮光帘调到50%"
    sample = site.read()
    original = site.snapshot()
    registry = deepcopy(site.registration)
    policy = deepcopy(site.policy)
    if fault == "thread":
        registry["thread"] = "different"
    if fault == "duplicate":
        registry["read_nodes"][-1]["node_id"] = registry["read_nodes"][0]["node_id"]
    if fault == "position":
        policy["curtain_positions"] = [25]
    if fault == "lamp":
        policy["room_named_lamp_control"] = False
    if fault == "moving":
        next(d for d in sample["devices"] if d["product_type"] == 6)["state"]["target_position_percent"] = 75
    if fault == "pause":
        text = "遮光帘停一下"
        steps = [dict(device="遮光帘", operation="halt")]
    if fault == "scene":
        text = policy["registered_scenes"][0]["name"] + "，" + text
    if fault == "second_curtain":
        row = next(d for d in sample["devices"] if d["product_type"] == 6)
        sample["devices"].append(dict(row, label="窗帘2", display_name="新帘"))
    pair = _pair_advice(opts, text, steps)

    def check(reg):
        return review.review(
            *pair,
            sample,
            native=scene,
            policy=policy,
            scene_revision=planner.catalog(policy)["revision"],
            pro_curtain_registration=reg,
            now=datetime.now(UTC),
            **{k: v for k, v in opts.items() if k not in FLAGS},
        )

    if fault == "normal":
        assert check(None) == review.Review("unsupported")
        assert check(registry) == review.Review("lamp_curtain", 2, 2)
    elif fault in ("pause", "moving"):
        assert check(registry) == review.Review("unsupported_pause" if fault == "pause" else "unsupported")
    else:
        with pytest.raises(ValueError):
            check(registry)
    assert site.gw.mock_commands_sent == 0 and site.snapshot() == original


@pytest.mark.parametrize(
    "fault,writes,outcome",
    [
        ("none", 2, "verified"),
        ("first_ack", 1, "requires_review"),
        ("second_ack", 2, "requires_review"),
        ("vote", 0, "held"),
        ("different_device", 2, "readback_mismatch"),
    ],
)
def test_independent_registered_pair_runner(site, suite, fault, writes, outcome):
    # This is a separate registered recipe. A free-form pair never grants it approval.
    initial = site.snapshot()
    existing = site.policy["registered_scenes"][0]
    recipe = dict(
        id=existing["id"],
        name=existing["name"],
        steps=[dict(targets="named_lamps", goals={"色温灯2": False}), dict(targets="room_curtains", goal=50)],
    )
    rev = planner.prepare(recipe, site.registration, site.policy, site.read())["revision"]
    existing.update(recipe, revision=rev)
    raw = existing["name"]
    sample = site.read()
    # An archived turn bound to the old directory must not invoke the new recipe.
    with pytest.raises(ValueError, match="different_scene_directory"):
        site.select(13, sample)
    nomination = dict(
        target="scene",
        action="run_scene",
        scene_id=existing["id"],
        revision=planner.catalog(site.policy)["revision"],
    )
    offer, selection = scene.offer_and_frame(site.policy, sample, nomination)
    assert offer["targets"] == 2 and len(selection.frame["steps"]) == 2

    def vote(frame):
        advice = _synthetic_votes(frame)
        if fault == "vote":
            advice["steps"][1]["goal"] = 25
        return advice

    def write(child, snapshot, member, decision):
        assert decision["target"] == member["label"]
        receipt = bench._mock_write(site, child, member)
        if (fault, site.gw.mock_commands_sent) in (("first_ack", 1), ("second_ack", 2)):
            receipt["gateway_ack"] = None
        if fault == "different_device" and site.gw.mock_commands_sent == 2:
            site.change({site.labels["色温灯4"]: {"l": 46}})
        return receipt

    def fresh(snap):
        age = datetime.now(UTC) - datetime.fromisoformat(snap["observed_at"])
        return 0 <= age.total_seconds() <= 5

    def replay():
        return scene.run(
            site.policy,
            "synthetic-pair",
            offer,
            raw=raw,
            read=site.read,
            fresh=fresh,
            score=vote,
            write=write,
            selection=selection,
        )

    result = replay()
    assert result["status"] == outcome and result["complete"] is (outcome == "verified")
    assert result["verified_writes"] == writes - int(fault in ("first_ack", "second_ack"))
    sent = site.gw.mock_commands_sent
    assert sent == writes + int(fault == "different_device")
    assert replay() == result and site.gw.mock_commands_sent == sent
    expected = deepcopy(initial)
    if writes:
        expected[site.labels["色温灯2"]]["p"] = False
    if writes == 2:
        expected[site.labels["窗帘1"]].update(cp=50, tp=50)
    if fault == "different_device":
        expected[site.labels["色温灯4"]]["l"] = 46
    assert site.snapshot() == expected
    site.restore(initial)


@pytest.mark.parametrize("start,goal", [(25, 50), (50, 25)])
def test_synthetic_pause_wire_separate_from_position_interface(site, suite, start, goal):
    import time

    import home_base_curtain_session as curtains

    opts = suite[1]
    raw = "遮光帘停一下"
    pair = _pair_advice(opts, raw, [dict(device="遮光帘", operation="halt")])
    original = site.snapshot()
    with site.gw.lock:
        (drive,) = (node for node in site.gw.nodes if node["pt"] == 6)
        drive["params"].update(cp=start, tp=goal)
    before = site.read()
    p = curtains.project(*pair, before, now=datetime.now(UTC), pro_lan=True, **opts)
    assert not p.goals and p.pause.label == "窗帘1"
    with pytest.raises(ValueError, match="no_position_proposal"):
        curtains.prepare(
            p, planner=planner, registration=site.registration, policy=site.policy, observation=before
        )
    assert site.gw.mock_commands_sent == 0
    time.sleep(0.01)
    sent, ack = site.pause(p.pause.label, 61)
    first = site.read()
    time.sleep(0.26)
    second = site.read()
    assert (
        curtains.audit_pause(
            p.pause,
            registration=site.registration,
            expected_id=61,
            sent=sent,
            ack=ack,
            before=before,
            first=first,
            second=second,
            now=datetime.now(UTC),
        )
        == "stationary_before_target"
    )
    assert site.gw.mock_commands_sent == 1
    site.restore(original)
