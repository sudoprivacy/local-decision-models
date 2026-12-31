"""Synthetic tests for the offline projection. No runtime or service is started."""

import hashlib
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from office_room_inputs import batch, records

NOW = datetime(2026, 12, 30, tzinfo=UTC)


@pytest.fixture
def adapter(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_office_room

    return home_base_office_room


def fixture(index=0, **step):
    record = list(records())[index]
    if not step:
        step = dict(device="阅读灯", operation="brightness", value=50)
    plan = dict(mode="advice", executed=False, route="write", preserve=[], steps=[step], inference_ms=75)
    case = dict(record=record, plan=plan)
    data = deepcopy(record["snapshot"])
    data["observed_at"] = NOW.isoformat()
    for row in data["devices"]:
        row["online"] = True
    data["devices"][0]["state"] = dict(power=True, brightness_percent=40, color_temperature_kelvin=4000)
    return case, data


def project(adapter, pair):
    case, data = pair
    return adapter.project(case, case["record"]["text"], data, room="办公室", now=NOW)


def test_frame_and_catalog(adapter):
    assert (
        hashlib.sha256(batch()).hexdigest()
        == "2602d7a5f42a78e75f693833b957020763af72b6e9c9916f69b61fc14c27f127"
    )
    case, data = fixture()
    data["devices"].reverse()
    frozen = deepcopy((case, data))
    out = project(adapter, (case, data))
    assert out["target"] == "灯1" and out["action"] == "brighten"
    assert out["room_brightness"] == dict(before=40, goal=50, amount=50, mode="set", literal="50%")
    assert out["executed"] is False and out["mode"] == "advice" and frozen == (case, data)
    with pytest.raises(ValueError, match="different_request"):
        adapter.project(case, "改成别的", data, room="办公室", now=NOW)
    with pytest.raises(ValueError, match="different_request"):
        adapter.project(case, case["record"]["text"], data, room="茶室", now=NOW)


@pytest.mark.parametrize("delta", [-6, 1])
def test_age(adapter, delta):
    case, data = fixture()
    data["observed_at"] = (NOW + timedelta(seconds=delta)).isoformat()
    with pytest.raises(ValueError, match="stale_snapshot"):
        project(adapter, (case, data))


@pytest.mark.parametrize("change", ["renamed", "missing", "channel", "product", "duplicate", "label"])
def test_drift_rejected_even_on_unselected_node(adapter, change):
    case, data = fixture()
    nodes = data["devices"]
    if change == "renamed":
        nodes[1]["display_name"] = "别的"
    elif change == "missing":
        nodes.pop()
    elif change == "channel":
        del nodes[1]["state"]["channel_power"]["2"]
    elif change == "product":
        nodes[1]["product_type"] = 7
    elif change == "label":
        nodes[0]["label"] = "灯2"
    else:
        nodes[1]["display_name"] = "阅读灯"
    with pytest.raises(ValueError, match="catalog"):
        project(adapter, (case, data))


@pytest.mark.parametrize(
    "key,value",
    [
        ("steps", []),
        ("route", "mentor"),
        ("executed", 0),
        ("executed", True),
        ("mode", "live"),
        ("abstained", "unverified"),
        ("preserve", ["窗帘1"]),
        (
            "steps",
            [
                dict(device="阅读灯", operation="brightness", value=50),
                dict(device="窗帘1", operation="position", value=25),
            ],
        ),
    ],
)
def test_never_reduce_or_redeliver(adapter, key, value):
    case, data = fixture()
    case["plan"][key] = value
    assert project(adapter, (case, data)) is None


@pytest.mark.parametrize(
    "bad", ["extra", "wrong_unit", "partial", "ambiguous", "unlit", "offline", "already"]
)
def test_grounded_lamp(adapter, bad):
    case, data = fixture()
    node = data["devices"][0]
    if bad == "extra":
        case["plan"]["steps"][0]["channel"] = 1
    elif bad == "unlit":
        node["state"]["power"] = False
    elif bad == "offline":
        node["online"] = False
    elif bad == "already":
        node["state"]["brightness_percent"] = 50
    else:
        case["record"]["text"] = {"wrong_unit": "50K", "partial": "150%", "ambiguous": "50% 或 50%"}[bad]
    assert project(adapter, (case, data)) is None


def test_registered_scene_is_not_a_physical_endpoint(adapter):
    case, data = fixture(device="晚间阅读", operation="run")
    case["record"].update(registered_scenes=["晚间阅读"], text="现在执行晚间阅读")
    assert project(adapter, (case, data)) is None
    case["record"]["registered_scenes"] = []
    with pytest.raises(ValueError, match="unknown_target"):
        project(adapter, (case, data))


def test_channel_numbers_are_not_truth_values(adapter):
    case, data = fixture(8, device="开关面板1", operation="close", channel=2)
    state = data["devices"][1]["state"]
    assert project(adapter, (case, data)) is None
    state["channel_power"]["2"] = False
    result = project(adapter, (case, data))
    assert result["action"] == "close_contact" and result["room_contact"] == dict(
        before=False, channel=2, goal=True
    )
    case["plan"]["steps"][0]["channel"] = True
    with pytest.raises(ValueError, match="channel"):
        project(adapter, (case, data))


def test_position_requires_calibrated_idle_motor(adapter):
    case, data = fixture(4, device="窗帘1", operation="position", value=25)
    state = data["devices"][3]["state"]
    state.update(travel_calibrated=True, position_percent=0, target_position_percent=35)
    assert project(adapter, (case, data)) is None
    state["target_position_percent"] = 0
    assert project(adapter, (case, data))["curtain_position"] == {"before": 0, "goal": 25}
    state["travel_calibrated"] = 1
    assert project(adapter, (case, data)) is None


@pytest.mark.parametrize("registered,options", [(False, False), (True, False), (True, True)])
def test_projection_requires_the_original_turn_and_pins(adapter, tmp_path, registered, options):
    import home_base_room_service as service

    case, data = fixture()
    doc = case["record"]
    text = doc.pop("text")
    if registered:
        text = text.replace("阅读灯", "灯1")
    source = tmp_path / "room.json"
    source.write_bytes(service.encoded(doc))
    pin = service.sha(source.read_bytes())
    packet = service.packet(
        "a" * 64, pin, text, registered_names=registered, lamp_sets=options, room_options=options
    )
    plan = dict(case["plan"], schema="home.turn.experiment.v1", request_binding="3" * 64)
    reply = dict(
        schema=packet["schema"],
        plan=plan,
        cloud=False,
        scheduled=False,
        batches=1,
        planner_ms=84,
        binding=service.wire.digest([packet, plan, 84, 1] + ([0] if options else [])),
    )
    if options:
        reply["scope_batches"] = 0
    selection = dict(
        source=source,
        catalog_pin=pin,
        kit_pin="a" * 64,
        registered_names=registered,
        lamp_sets=options,
        room=doc["room"],
        now=NOW,
    )

    def check(request=packet, answer=reply, message=text, **changes):
        return adapter.project_session(request, answer, message, data, **(selection | changes))

    if options:
        with pytest.raises(ValueError):
            check()
        selection["room_options"] = True
    change = check()
    assert change["target"] == "灯1" and change["room_brightness"]["goal"] == 50
    for flag in ("registered_names", "lamp_sets", "room_options"):
        with pytest.raises(ValueError, match="invalid_session_options"):
            check(**{flag: int(selection.get(flag, False))})
    for mismatch in [
        dict(request=dict(packet, id="1" * 32)),
        dict(answer=dict(reply, planner_ms=0)),
        dict(message=text + "。"),
        dict(kit_pin="e" * 64),
        dict(catalog_pin="f" * 64),
        dict(registered_names=not registered),
        dict(room_options=not options),
        dict(room="隔壁"),
        dict(now=NOW + timedelta(seconds=6)),
    ]:
        with pytest.raises(ValueError):
            check(**mismatch)
    data["devices"][0]["state"]["brightness_percent"] = 50
    assert check() is None
    source.write_bytes(b"{}")
    with pytest.raises(ValueError, match="room_changed"):
        check()
