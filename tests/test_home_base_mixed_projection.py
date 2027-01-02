"""Lab checks for mixed actuator projection. No real gateway or state."""

from copy import deepcopy
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_mixed_projection as lab
    from home_base_prepare import encoded, sha

    svc = lab.service
    stamp = datetime(2026, 12, 15, 12, tzinfo=UTC)
    rows = [
        dict(product_type=3, label="色温灯2", display_name="天灯", state={}),
        dict(
            product_type=7,
            label="控制器1",
            display_name="侧箱",
            state={"channel_power": {"1": None, "2": None}},
        ),
        dict(product_type=13, label="双键1", display_name="门口", state={"channel_power": {"1": None}}),
        dict(product_type=6, label="窗帘1", display_name="西窗", state={}),
        dict(product_type=138, label="传感器1", display_name="照度", state={}),
    ]
    doc = dict(room="草厅", registered_rooms=["草厅", "画厅"], snapshot=dict(devices=rows))
    path = tmp_path / "catalog.json"
    raw = encoded(doc)
    path.write_bytes(raw)
    kit = "1" * 64
    config = dict(source=path, catalog_pin=sha(raw), room=doc["room"], kit_pin=kit, now=stamp)
    obs = deepcopy(doc["snapshot"])
    obs["observed_at"] = stamp.isoformat()
    for row, state in zip(
        obs["devices"],
        [
            dict(power=False, brightness_percent=80, color_temperature_kelvin=3900),
            dict(backlight_on=False, channel_power={"1": True, "2": False}),
            dict(backlight_on=True, channel_power={"1": True}),
            dict(travel_calibrated=True, position_percent=27, target_position_percent=27),
            dict(illuminance_lux=33),
        ],
        strict=True,
    ):
        row.update(state=state, online=True)

    def project(
        text="打开天灯，闭合侧箱第二路",
        steps=None,
        keep=(),
        *,
        route="write",
        before=None,
        config_override=None,
    ):
        req = svc.packet(kit, sha(raw), text, **lab._FLAGS)
        if steps is None:
            steps = [dict(device="天灯", operation="on"), dict(device="侧箱", operation="close", channel=2)]
        plan = dict(
            schema="home.turn.experiment.v1",
            mode="advice",
            executed=False,
            inference_ms=115,
            request_binding="a" * 64,
            route=route,
            steps=steps,
            preserve=list(keep),
        )
        respond = svc.responder(
            req["kit"], path, sha(raw), lambda *_: (plan, 1, 0), registered_names=True, lamp_sets=True
        )
        reply = respond(req)
        return lab.project(req, reply, text, before or obs, **(config | (config_override or {})))

    def later(delta=1):
        frame = deepcopy(obs)
        frame["observed_at"] = (stamp + timedelta(seconds=delta)).isoformat()
        return frame

    return project, later, path, stamp


def test_channel_count_never_projects_as_a_specific_contact(lab):
    project, *_ = lab
    with pytest.raises(ValueError, match="different_mixed_address"):
        project(text="打开天灯，闭合侧箱两个触点")
    assert project(text="打开天灯，闭合侧箱第二个触点").changes


def test_both_members_and_stale_or_partial_readbacks(lab):
    project, later, path, now = lab
    case = project()
    assert case.changes == ((("色温灯2", "power"), True), (("控制器1", "channel_power.2"), True))
    with pytest.raises(ValueError, match="reused"):
        case.check(later(0), source=path, now=now)
    after = later()
    after["devices"][0]["state"]["power"] = True
    with pytest.raises(ValueError, match="readback"):
        case.check(after, source=path, now=now + timedelta(seconds=1))
    after["devices"][1]["state"]["channel_power"]["2"] = True
    after["devices"][4]["state"]["illuminance_lux"] = 78
    done = case.check(after, source=path, now=now + timedelta(seconds=1))
    with pytest.raises(ValueError, match="restore_boundary"):
        case.check(later(2), source=path, now=now + timedelta(seconds=2), after=now)
    with pytest.raises(ValueError, match="reused"):
        case.check(later(), source=path, now=now + timedelta(seconds=2), after=done)
    case.check(later(2), source=path, now=now + timedelta(seconds=2), after=done)


@pytest.mark.parametrize(
    "changed", ["preserved", "other", "extra", "brightness", "unknown", "moving", "offline", "stale"]
)
def test_independent_readback_of_all_actuators(lab, changed):
    project, later, path, now = lab
    case = project(
        "色温灯2照旧，点亮控制器1自身背光", [dict(device="控制器1", operation="backlight_on")], ["色温灯2"]
    )
    assert case.preserve == ("色温灯2",)
    assert case.changes == ((("控制器1", "backlight_on"), True),)
    frame = later()
    rows = frame["devices"]
    rows[1]["state"]["backlight_on"] = True
    case.check(frame, source=path, now=now + timedelta(seconds=1))
    if changed == "preserved":
        rows[0]["state"]["power"] = True
    if changed == "other":
        rows[2]["state"]["backlight_on"] = False
    if changed == "extra":
        rows[1]["state"]["channel_power"]["2"] = True
    if changed == "brightness":
        rows[0]["state"]["brightness_percent"] = 79
    if changed == "unknown":
        rows[1]["state"]["channel_power"]["1"] = 1
    if changed == "moving":
        rows[3]["state"]["target_position_percent"] = 33
    if changed == "offline":
        rows[3]["online"] = False
    if changed == "stale":
        now += timedelta(seconds=6)
    with pytest.raises(ValueError):
        case.check(frame, source=path, now=now + timedelta(seconds=1))


def test_complete_goals_no_redundant_changes(lab):
    project, later, _, _ = lab
    before = later(0)
    before["devices"][0]["state"]["power"] = True
    case = project(before=before)
    assert len(case.goals) == 2 and len(case.changes) == 1
    before["devices"][1]["state"]["channel_power"]["2"] = True
    case = project(before=before)
    assert len(case.goals) == 2 and case.changes == ()


def test_refuse_partial_unsupported_and_wrong_address(lab):
    project, _, _, _ = lab
    assert project(steps=[], route="mentor") is None
    assert (
        project(
            steps=[
                dict(device="天灯", operation="brightness", value=82),
                dict(device="侧箱", operation="close", channel=2),
            ]
        )
        is None
    )
    with pytest.raises(ValueError, match="incomplete"):
        project(steps=[dict(device="天灯", operation="on")])
    for t in ["天灯打开，侧箱第一路合上", "画厅打开天灯和侧箱第2路", "点亮天灯和侧箱背光"]:
        with pytest.raises(ValueError, match="different_mixed_address"):
            project(t)
    with pytest.raises(ValueError, match="different_request"):
        project(config_override={"room": "画厅"})
    with pytest.raises(ValueError):
        project(config_override={"kit_pin": "0" * 64})
