"""Synthetic unit tests for whole-room nominations. No office identity or control service."""

from copy import deepcopy
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from office_room_inputs import records

NOW = datetime(2027, 1, 1, tzinfo=UTC)
LAMPS = ["阅读灯", "左壁灯", "右壁灯", "台灯"]
ALL = [dict(device=name, operation="off") for name in LAMPS]
SCENE = [dict(device="电影时间", operation="run")]


@pytest.fixture
def trial(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_collective_session as bridge
    import home_base_room_service as service

    doc = next(records())
    doc.pop("text")
    doc["registered_scenes"] = ["电影时间", "休息"]
    doc["snapshot"]["devices"].extend(
        dict(label=f"灯{i}", display_name=name, product_type=3, state={})
        for i, name in enumerate(LAMPS[1:], 2)
    )
    path = tmp_path / "room.json"
    path.write_bytes(service.encoded(doc))
    pin = service.sha(path.read_bytes())
    observation = deepcopy(doc["snapshot"])
    observation["observed_at"] = NOW.isoformat()
    for row in observation["devices"]:
        row["online"] = True
        if row["product_type"] == 3:
            row["state"] = dict(
                power=row["label"] == "灯2", brightness_percent=65, color_temperature_kelvin=3500
            )
    observation["devices"].reverse()
    directory = dict(
        revision="a" * 64,
        scenes=[
            dict(id=f"local{i}", name=n, description="测试场景")
            for i, n in enumerate(doc["registered_scenes"])
        ],
    )

    def project(
        text, steps, *, route="write", preserve=(), scoped=0, tamper=False, different=False, **options
    ):
        flags = dict(registered_names=True, lamp_sets=True, room_options=True)
        packet = service.packet("f" * 64, pin, text, **flags)
        plan = dict(
            schema="home.turn.experiment.v1",
            mode="advice",
            route=route,
            executed=False,
            request_binding="e" * 64,
            inference_ms=20,
            preserve=list(preserve),
            steps=deepcopy(steps),
        )
        reply = dict(
            schema=packet["schema"],
            plan=plan,
            cloud=False,
            scheduled=False,
            planner_ms=25,
            batches=1,
            scope_batches=scoped,
            binding=service.wire.digest([packet, plan, 25, 1, scoped]),
        )
        if tamper:
            plan["steps"].reverse()
        config = dict(
            source=path,
            catalog_pin=pin,
            kit_pin="f" * 64,
            room=doc["room"],
            now=NOW,
            scene_directory=directory,
            scene_revision="a" * 64,
            **flags,
        )
        config.update(options)
        return bridge.project(packet, reply, text + ("。" if different else ""), observation, **config)

    return project, directory, observation


@pytest.mark.parametrize("op", ["on", "off"])
def test_membership_includes_satisfied_lamps_in_model_order(trial, op):
    project, _, _ = trial
    text = "把这里所有灯都" + ("打开" if op == "on" else "关掉")
    assert project(text, [dict(s, operation=op) for s in ALL]) == dict(
        target="group", action="turn_" + op, group="全部灯具", members=["灯1", "灯2", "灯3", "灯4"]
    )


def test_only_registered_scene_identity_transferred(trial):
    project, directory, _ = trial
    directory["scenes"].reverse()
    assert project("运行电影时间", SCENE) == dict(
        target="scene", action="run_scene", scene_id="local0", revision="a" * 64
    )


@pytest.mark.parametrize("fault", ["name", "duplicate_id", "duplicate_name", "changed", "missing", "extra"])
def test_scene_drift(trial, fault):
    project, directory, _ = trial
    first, second = directory["scenes"]
    if fault == "name":
        first["name"] = "其他"
    elif fault == "duplicate_id":
        second["id"] = first["id"]
    elif fault == "duplicate_name":
        second["name"] = first["name"]
    elif fault == "changed":
        directory["revision"] = "b" * 64
    elif fault == "missing":
        directory.clear()
    else:
        second["steps"] = []
    with pytest.raises(ValueError):
        project("运行电影时间", SCENE)


@pytest.mark.parametrize(
    "text,steps,opts",
    [
        ("关闭全部灯", ALL[:-1], {}),
        ("关闭全部灯", ALL[:2], {}),
        ("关闭全部灯", ALL[:3] + [dict(device="窗帘1", operation="off")], {}),
        ("关闭全部灯", ALL[:3] + [dict(device="台灯", operation="on")], {}),
        ("关闭全部灯", ALL, {"scoped": 1}),
        ("关掉茶室的灯", ALL, {}),
        ("保留灯1", ALL, {}),
        ("关闭全部灯", ALL, {"preserve": ["窗帘1"]}),
        ("关闭左壁灯", ALL, {}),
        ("全部灯调到15%", ALL, {}),
        ("一小时后关灯", ALL, {}),
        ("让窗帘1停下来", [dict(device="窗帘1", operation="halt")], {}),
        ("运行电影时间然后关台灯", SCENE, {}),
        ("休息和电影时间", SCENE, {}),
        ("只要休息", SCENE, {}),
        ("电影时间再来一次电影时间", SCENE, {}),
        ("稍等20秒运行电影时间", SCENE, {}),
        ("查设备", [], {"route": "inventory"}),
        ("取消", [], {"route": "stop"}),
    ],
)
def test_no_subset_no_assumed_actions(trial, text, steps, opts):
    project, _, _ = trial
    assert project(text, steps, **opts) is None


@pytest.mark.parametrize("fault", ["offline", "duplicate", "missing", "power", "level", "changed", "stale"])
def test_packet_and_inventory_errors(trial, fault):
    project, _, observation = trial
    first = observation["devices"][0]
    if fault == "offline":
        first["online"] = False
    elif fault == "duplicate":
        observation["devices"].append(deepcopy(first))
    elif fault == "missing":
        observation["devices"].pop()
    elif fault == "changed":
        first["display_name"] = "其他灯"
    elif fault == "stale":
        observation["observed_at"] = (NOW - timedelta(seconds=6)).isoformat()
    else:
        first["state"]["power" if fault == "power" else "brightness_percent"] = (
            1 if fault == "power" else True
        )
    with pytest.raises(ValueError):
        project("关掉所有灯", ALL)


@pytest.mark.parametrize(
    "options",
    [
        dict(tamper=True),
        dict(different=True),
        dict(room="茶室"),
        dict(kit_pin="0" * 64),
        dict(room_options=False),
    ],
)
def test_wrong_session(trial, options):
    project, _, _ = trial
    with pytest.raises(ValueError):
        project("关掉所有灯", ALL, **options)


@pytest.fixture
def numbered(monkeypatch):
    monkeypatch.setitem(globals(), "LAMPS", ["阅读灯", "书架灯1", "书架灯2", "台灯"])
    return [dict(device=n, operation="off") for n in LAMPS[1:3]]


def test_numbered_holds_whole_room_outside_the_family(numbered, trial):
    project, _, obs = trial
    for op in ("on", "off"):
        steps = [dict(s, operation=op) for s in reversed(numbered)]
        text = ("打开" if op == "on" else "关掉") + "所有书架灯"
        assert project(text, steps, scoped=1) == dict(
            target="group", group="全部书架灯", action="turn_" + op, members=["灯3", "灯2"]
        )
        assert project(text, steps) is None
    next(row for row in obs["devices"] if row["label"] == "灯4")["online"] = False
    with pytest.raises(ValueError, match="unverified_lamp_reading"):
        project("关闭所有书架灯", numbered, scoped=1)


@pytest.mark.parametrize(
    "text",
    [
        "关闭所有灯",
        "关闭所有书架灯3",
        "关闭书架灯，除了书架灯2",
        "关闭台灯和所有书架灯",
        "关闭所有书架灯和灯1",
        "关闭第三盏书架灯",
        "关闭这三盏书架灯",
        "关闭所有书架灯再运行电影时间",
        "把书架灯调到55%",
        "关闭茶室的全部书架灯",
        "15分钟后关掉所有书架灯",
        "关掉书架灯，书架灯都要关",
    ],
)
def test_numbered_rejects_scope_changes(numbered, trial, text):
    assert trial[0](text, numbered, scoped=1) is None


def test_numbered_rejects_mixed_and_incomplete_outputs(numbered, trial):
    project, _, _ = trial
    a, b = numbered
    other = dict(a, device="阅读灯")
    for steps in ([a], [other, b], [a, b, other], [a, dict(b, operation="on")], SCENE):
        assert project("关闭全部书架灯", steps, scoped=1) is None
    assert project("关闭全部书架灯", numbered, preserve=["台灯"], scoped=1) is None
    assert project("运行电影时间", SCENE, scoped=1) is None


def test_missing_scope_vote_cannot_widen_a_numbered_request(numbered, trial):
    project, _, _ = trial
    everything = [dict(s, device=n) for s, n in zip(ALL, LAMPS, strict=True)]
    for text in ("关闭所有书架灯", "关闭书架灯3", "关闭三盏书架灯"):
        for scope in (0, 1):
            assert project(text, everything, scoped=scope) is None
    assert project("关掉全部灯", everything)["group"] == "全部灯具"


@pytest.mark.parametrize("action", ["on", "off"])
def test_shared_ending_uses_explicit_inventory_subset_only_when_enabled(trial, action):
    project, _, obs = trial
    text = ("打开" if action == "on" else "关闭") + "所有壁灯"
    steps = [dict(device=name, operation=action) for name in ("右壁灯", "左壁灯")]
    assert project(text, steps, scoped=1) is None
    assert project(text, steps, selected_families=True) is None
    value = project(text, steps, scoped=1, selected_families=True)
    assert value["action"] == "turn_" + action
    assert value["members"] == ["灯3", "灯2"]
    key, fingerprint, mask = value["group"].split("/")
    assert key == "选定灯具" and len(fingerprint) == 24 and mask == "6"
    obs["devices"].reverse()
    assert project(text, steps, scoped=1, selected_families=True) == value
    with pytest.raises(ValueError, match="invalid_family_mode"):
        project(text, steps, scoped=1, selected_families=1)


@pytest.mark.parametrize(
    "text",
    [
        "关闭所有灯",
        "关闭所有壁灯和台灯",
        "关闭所有壁灯和灯4",
        "关闭所有壁灯，除了右壁灯",
        "关闭所有壁灯，运行电影时间",
        "关闭茶室的所有壁灯",
        "关闭三盏壁灯",
        "等10秒再关闭所有壁灯",
        "关闭所有壁灯并调至40%",
    ],
)
def test_ambiguous_family_cannot_be_projected_as_a_selected_set(trial, text):
    assert trial[0](text, ALL[1:3], selected_families=True, scoped=1) is None


def test_explicit_subset_requires_the_exact_proposed_family(trial):
    project, _, obs = trial
    a, b = ALL[1:3]
    for steps in ([a], [a, ALL[0]], [a, b, ALL[0]], ALL, [a, dict(b, operation="on")]):
        assert project("关闭所有壁灯", steps, selected_families=True, scoped=1) is None
    assert project("关闭所有壁灯", [a, b], selected_families=True, scoped=1, preserve=["阅读灯"]) is None
    next(row for row in obs["devices"] if row["label"] == "灯4")["display_name"] = "旁边的壁灯"
    with pytest.raises(ValueError, match="different_catalog"):
        project("关闭所有壁灯", [a, b], selected_families=True, scoped=1)
