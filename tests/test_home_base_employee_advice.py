"""Bind synthetic registered service replies to the employee's current observation."""

from copy import deepcopy
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from office_registered_cases import catalog, turns

NOW = datetime(2027, 1, 1, tzinfo=UTC)
KIT = "a" * 64
FLAGS = dict(registered_names=True, lamp_sets=True, room_options=True)
BRIGHT = dict(device="筒灯", operation="brightness", value=50)
PANEL = dict(device="开关面板3", operation="close", channel=2)
MOTOR = dict(device="窗帘1", operation="position", value=25)
MOTION = dict(device="移动照度传感器1", operation="motion")


@pytest.fixture
def site(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_office_room as office
    import home_base_room_service as svc

    doc = dict(catalog(), registered_scenes=["下班离场", "上班到岗"])
    source = tmp_path / "room.json"
    raw = svc.encoded(doc)
    source.write_bytes(raw)
    pin = svc.sha(raw)
    obs = dict(deepcopy(doc["snapshot"]), observed_at=NOW.isoformat())
    for row in obs["devices"]:
        row["online"] = True
        state = row["state"]
        if row["product_type"] == 3:
            state.update(power=True, brightness_percent=40, color_temperature_kelvin=4000)
        elif row["product_type"] == 6:
            state.update(position_percent=0, target_position_percent=0, travel_calibrated=True)
        elif row["product_type"] == 138:
            state.update(illuminance_lux=37, motion_detected=False)
        else:
            state.update(backlight_on=False)
            state["channel_power"] = dict.fromkeys(state["channel_power"], False)

    def trial(
        text,
        *steps,
        route="write",
        preserve=(),
        scoped=0,
        tamper=False,
        registered=False,
        reply=False,
        **overrides,
    ):
        packet = svc.packet(KIT, pin, text, **FLAGS)
        plan = dict(
            schema="home.turn.experiment.v1",
            mode="advice",
            executed=False,
            inference_ms=1,
            steps=list(steps),
            preserve=list(preserve),
            route=route,
            request_binding="b" * 64,
        )
        answer = dict(
            schema=packet["schema"],
            scheduled=False,
            cloud=False,
            plan=plan,
            planner_ms=2,
            batches=1,
            scope_batches=scoped,
            binding=svc.wire.digest([packet, plan, 2, 1, scoped]),
        )
        if tamper:
            plan["inference_ms"] += 1
        args = dict(room=doc["room"], source=source, catalog_pin=pin, kit_pin=KIT, now=NOW)
        if registered:
            args.update(
                scene_directory=dict(
                    revision="e" * 64,
                    scenes=[
                        dict(name="下班离场", id="away", description="离场设置"),
                        dict(name="上班到岗", id="arrive", description="上班设置"),
                    ],
                ),
                scene_revision="e" * 64,
            )
            translate = office.registered_reply if reply else office.registered_turn
            return translate(packet, answer, text, obs, **(args | overrides))
        return office.employee_advice(packet, answer, text, obs, **(args | overrides))

    return trial, obs["devices"]


@pytest.fixture
def session(site):
    trial, _ = site
    return lambda *args, **kw: trial(*args, registered=True, **kw)


SCENE = dict(device="下班离场", operation="run")
POWER = dict(device="筒灯", operation="off")


def test_registered_identity_and_revisions(session):
    a = session("执行下班离场", SCENE)
    assert a["target"] == "scene" and a["scene_id"] == "away"
    assert a["action"] == "run_scene" and a["revision"] == "e" * 64 and not a["executed"]
    assert session("执行上班到岗", SCENE) is None
    assert session("打开射灯并执行下班离场", SCENE) is None
    assert session("执行下班离场", SCENE, scene_directory=None) is None
    assert session("过20秒执行下班离场", SCENE) is None
    with pytest.raises(ValueError, match="different_scene_directory"):
        session("下班离场", SCENE, scene_revision="a" * 64)
    with pytest.raises(ValueError, match="different_scene_names"):
        session("下班离场", SCENE, scene_directory=dict(revision="e" * 64, scenes=[]))


def test_registered_power_goals(session):
    assert session("关掉筒灯", POWER)["target"] == "色温灯2"
    assert session("关掉色温灯2", POWER)["action"] == "turn_off"
    assert session("打开筒灯", dict(POWER, operation="on"))["action"] == "turn_on"
    assert session("关掉灯带2", POWER) is None
    assert session("把筒灯和射灯都关闭", POWER) is None
    assert session("关掉筒灯，射灯不要动", POWER, preserve=["射灯"]) is None
    assert session("关掉筒灯，灯带1调亮度", POWER, dict(BRIGHT, device="灯带1")) is None
    assert session("把筒灯调到50%", POWER) is None
    assert session("关掉筒灯", POWER, scoped=1) is None
    assert session("关掉筒灯", POWER, scene_directory=None)["action"] == "turn_off"
    assert session("把筒灯调到50%", BRIGHT)["action"] == "brighten"
    assert session("查看筒灯状态", dict(POWER, operation="status"), route="read")["action"] == "read"


def test_catalog_and_utterances():
    assert len(list(turns())) == len(set(turns())) == 76
    assert len(catalog()["snapshot"]["devices"]) == 13


def test_holds_are_distinct_from_integrity_failures(session):
    for route, steps in (("stop", ()), ("mentor", ()), ("write", (POWER, dict(BRIGHT, device="射灯")))):
        result = session("关闭筒灯，射灯调到50%", *steps, route=route, reply=True)
        assert result["action"] == "hold" and result["target"] is None and result["executed"] is False
    with pytest.raises(ValueError):
        session("别执行下班离场", route="stop", reply=True, tamper=True)
    with pytest.raises(ValueError):
        session("别执行下班离场", route="stop", reply=True, now=NOW + timedelta(seconds=6))
    assert session("关闭射灯", POWER, reply=True) is None


@pytest.mark.parametrize(
    "text,route,step,label,action",
    [
        ("查询办公室有哪些设备", "inventory", None, "room", "list_devices"),
        ("查询筒灯的状态", "read", dict(device="筒灯", operation="status"), "色温灯2", "read"),
        ("移动照度传感器1有没有检测到移动", "read", MOTION, "移动照度传感器1", "read_motion"),
        ("移动照度传感器1的照度", "read", dict(MOTION, operation="lux"), "移动照度传感器1", "read_lux"),
        ("筒灯亮度调到50%", "write", BRIGHT, "色温灯2", "brighten"),
        ("色温灯2亮度调到50%", "write", BRIGHT, "色温灯2", "brighten"),
        ("闭合开关面板3的第2路触点", "write", PANEL, "开关面板3", "close_contact"),
        ("窗帘1的位置调到25%", "write", MOTOR, "窗帘1", "position"),
    ],
)
def test_supported(site, text, route, step, label, action):
    trial, devices = site
    devices.reverse()
    before = deepcopy(devices)
    result = trial(text, *([] if step is None else [step]), route=route)
    assert result["target"] == label and result["action"] == action
    assert result["mode"] == "advice" and result["executed"] is False
    assert result["observed_at"] == NOW.isoformat() and devices == before


@pytest.mark.parametrize(
    "text,proposal",
    [
        ("射灯亮度调到50%", BRIGHT),
        ("茶室的筒灯亮度调到50%", BRIGHT),
        ("筒灯亮度调到50%，射灯也调到50%", BRIGHT),
        ("将筒灯调到50%，打开开关面板1背光", BRIGHT),
        ("10秒后将筒灯调到50%", BRIGHT),
        ("闭合开关面板3第1路触点", PANEL),
        ("闭合开关面板3第1路和第2路触点", PANEL),
        ("将窗帘1的位置调到35%", MOTOR),
        ("将窗帘1的位置调到25%再到40%", MOTOR),
        ("闭合开关面板1的第2路触点", dict(PANEL, device="开关面板1")),
    ],
)
def test_bound_but_inconsistent_proposal(site, text, proposal):
    trial, _ = site
    assert trial(text, proposal) is None


def test_never_flatten_or_infer(site):
    trial, rows = site
    assert trial("把筒灯调到50%，窗帘1调到25%", BRIGHT, MOTOR) is None
    assert trial("把筒灯调到50%，窗帘1不动", BRIGHT, preserve=["窗帘1"]) is None
    assert trial("把筒灯调到50%", BRIGHT, scoped=1) is None
    assert trial("查看筒灯状态", dict(device="射灯", operation="status"), route="read") is None
    assert trial("看看筒灯", route="inventory") is None
    assert trial("筒灯调到40%", dict(BRIGHT, value=40)) is None
    assert trial("保持现状", route="stop") is None
    assert trial("十分钟后提醒我", route="mentor") is None
    rows[1]["state"]["power"] = False
    assert trial("筒灯调到50%", BRIGHT) is None
    rows[-2]["online"] = False
    assert trial("查询移动照度传感器1状态", MOTION, route="read") is None


@pytest.mark.parametrize(
    "route,text,step", [("write", "筒灯调到50%", BRIGHT), ("read", "移动照度传感器1检测到移动了吗", MOTION)]
)
def test_invalid_context(site, route, text, step):
    trial, rows = site
    for args in (
        dict(tamper=True),
        dict(kit_pin="0" * 64),
        dict(catalog_pin="f" * 64),
        dict(room="茶室"),
        dict(now=NOW + timedelta(seconds=5, microseconds=1)),
        dict(now=NOW - timedelta(microseconds=1)),
    ):
        with pytest.raises(ValueError):
            trial(text, step, route=route, **args)
    rows[5]["state"]["channel_power"]["2"] = False
    with pytest.raises(ValueError, match="different_catalog"):
        trial(text, step, route=route)
    rows.pop()
    with pytest.raises(ValueError, match="different_catalog"):
        trial(text, step, route=route)


def test_unknown_reading(site):
    trial, rows = site
    rows[-2]["state"]["motion_detected"] = 1
    with pytest.raises(ValueError, match="missing_motion"):
        trial("移动照度传感器1检测到移动了吗", MOTION, route="read")
    rows[5]["state"]["channel_power"]["1"] = None
    assert trial("开关面板1的状态", dict(device="开关面板1", operation="status"), route="read") is None
