import json
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from office_room_inputs import records

NOW = datetime(2027, 1, 1, tzinfo=UTC)
SENSOR = "移动照度传感器1"
ASK = "请查一下" + SENSOR + "的照度"
LUX = [(SENSOR, "lux")]


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_read_session as read
    import home_base_room_service as service

    doc = next(records())
    doc.pop("text")
    doc["registered_scenes"] = ["电影时间"]
    source = tmp_path / "catalog.json"
    source.write_bytes(service.encoded(doc))
    pin = service.sha(source.read_bytes())
    sample = deepcopy(doc["snapshot"])
    sample.update(request_id="nonce", observed_at=NOW.isoformat())
    members = {}
    for row in sample["devices"]:
        row.update(online=True)
        pt = row["product_type"]
        members[row["label"]] = pt
        row["state"] = {
            3: dict(power=False, brightness_percent=95, color_temperature_kelvin=3000),
            6: dict(position_percent=24, target_position_percent=92, travel_calibrated=True),
            138: dict(illuminance_lux=0, motion_detected=False),
        }.get(pt, dict(backlight_on=False, channel_power={"2": False, "1": True}))
        row["state"]["private_extra"] = "never disclose"
    sample["devices"].reverse()

    def run(text=ASK, steps=LUX, route="read", *, tamper=False, scoped=0, live=False, **kwargs):
        packet = service.packet("f" * 64, pin, text, registered_names=True, lamp_sets=True, room_options=True)
        plan = dict(
            schema="home.turn.experiment.v1",
            route=route,
            mode="advice",
            executed=False,
            inference_ms=11,
            request_binding="c" * 64,
            preserve=[],
            steps=[dict(device=n, operation=op) for n, op in steps],
        )
        answer = dict(
            schema=packet["schema"],
            batches=1,
            planner_ms=15,
            scheduled=False,
            cloud=False,
            scope_batches=scoped,
            plan=plan,
            binding=service.wire.digest([packet, plan, 15, 1, scoped]),
        )
        if tamper:
            plan["steps"][0]["operation"] = "motion"
        opts = dict(
            room=doc["room"],
            source=source,
            catalog_pin=pin,
            kit_pin="f" * 64,
            members=members,
            request_id="nonce",
            started=NOW - timedelta(seconds=1),
            now=NOW,
        )
        opts.update(kwargs)
        if live:
            for key in ("request_id", "members", "started", "now"):
                del opts[key]
            return read.select_fresh(packet, answer, text, binding=tmp_path / "binding", **opts)
        return read.select(packet, answer, text, sample, **opts)

    return run, sample


def test_zero_is_real_and_observation_is_minimal(case):
    run, sample = case
    before = deepcopy(sample)
    result = run()
    assert not result.inventory and result.observed_at == NOW.isoformat()
    (item,) = result.readings
    assert item.label == item.name == SENSOR and item.fields == (("illuminance_lux", 0),)
    assert sample == before
    assert run("查" + SENSOR + "的移动", [(SENSOR, "motion")]).readings[0].fields == (
        ("motion_detected", False),
    )
    assert run("查一下灯1", [("阅读灯", "status")]).readings[0].label == "灯1"


def test_mixed_and_inventory(case):
    run, _ = case
    items = ["阅读灯", "开关面板1", "双路继电器1", "窗帘1", SENSOR]
    answer = run("查看" + "、".join(items), [(n, "status") for n in items])
    assert [r.name for r in answer.readings] == items
    assert dict(answer.readings[1].fields) == {
        "backlight_on": False,
        "channel_power.1": True,
        "channel_power.2": False,
    }
    assert dict(answer.readings[3].fields) == {"position_percent": 24}
    assert "private_extra" not in str([r.fields for r in answer.readings])
    info = run("这个房间有哪些设备", [], "inventory")
    assert not info.readings and set(info.inventory) == set(items)


@pytest.mark.parametrize(
    "text,steps,route",
    [
        (ASK, [("阅读灯", "status")], "read"),
        (ASK + "还有阅读灯", LUX, "read"),
        ("茶室" + ASK, LUX, "read"),
        ("查看电影时间", [("电影时间", "status")], "read"),
        ("查一下", LUX, "read"),
        (ASK, [], "inventory"),
        ("打开阅读灯", [("阅读灯", "on")], "write"),
        ("暂停", [], "stop"),
        ("创建规则", [], "mentor"),
        ("查阅读灯和灯1的状态", [("阅读灯", "status")], "read"),
    ],
)
def test_no_widening(case, text, steps, route):
    if text == "查阅读灯和灯1的状态":
        with pytest.raises(ValueError, match="conflicting_device_names"):
            case[0](text, steps, route)
    else:
        assert case[0](text, steps, route) is None


@pytest.mark.parametrize(
    "fault",
    [
        "offline",
        "missing",
        "request",
        "member",
        "stamp",
        "stale",
        "early",
        "changed",
        "nonce",
        "tamper",
        "room",
        "clock",
        "bool",
        "nan",
        "negative",
        "motion",
        "partial",
        "wrong_field",
        "not_calibrated",
    ],
)
def test_reject_corrupt_data(case, fault):
    run, sample = case
    sensor = sample["devices"][0]
    extra = {}
    if fault == "offline":
        sample["devices"][-1]["online"] = False
    elif fault == "missing":
        sample["devices"].pop()
    elif fault == "member":
        extra.update(members={})
    elif fault == "request":
        extra.update(request_id="other")
    elif fault == "nonce":
        extra.update(request_id="")
    elif fault == "clock":
        extra.update(started=NOW + timedelta(seconds=1))
    elif fault == "room":
        extra.update(room="其他")
    elif fault == "stamp":
        sample["observed_at"] = NOW.replace(tzinfo=None).isoformat()
    elif fault == "stale":
        extra.update(now=NOW + timedelta(seconds=5.1))
    elif fault == "early":
        sample["observed_at"] = (NOW - timedelta(seconds=1.1)).isoformat()
    elif fault == "changed":
        sample["devices"][-1]["display_name"] = "新的名字"
    elif fault == "tamper":
        extra.update(tamper=True)
    elif fault in ("bool", "nan", "negative"):
        sensor["state"]["illuminance_lux"] = {"bool": True, "nan": float("nan"), "negative": -1}[fault]
    elif fault == "motion":
        sensor["state"]["motion_detected"] = 1
        extra.update(steps=[(SENSOR, "motion")])
    elif fault == "partial":
        sample["devices"][-1]["state"]["power"] = 0
        extra.update(text=ASK + "还有阅读灯", steps=LUX + [("阅读灯", "status")])
    elif fault == "wrong_field":
        extra.update(text="阅读灯", steps=[("阅读灯", "lux")])
    elif fault == "not_calibrated":
        sample["devices"][1]["state"]["travel_calibrated"] = False
        extra.update(text="窗帘1", steps=[("窗帘1", "status")])
    with pytest.raises(ValueError):
        run(**extra)


@pytest.fixture
def transport(monkeypatch, case):
    import home_base_read_session as read

    _, sample = case
    nodes = [
        dict(node_id=i, label=r["label"], room_id=3, product_type=r["product_type"])
        for i, r in enumerate(sample["devices"], 1)
    ]
    status = dict(room_id=3, read_nodes=nodes, port=18101)
    employee = dict(actor="test", thread="room", status={"service_key": "test"})
    registration = [(1, status, employee)]
    monkeypatch.setattr(read.registered, "registration", lambda _: registration[0])

    def recheck(_, saved):
        if saved != registration[0]:
            raise ValueError("registration_changed")

    monkeypatch.setattr(read.registered, "recheck", recheck)
    attempts, delays, replies, closed = [], [], [], []
    monkeypatch.setattr(read.time, "sleep", delays.append)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW

    monkeypatch.setattr(read, "datetime", Clock)

    class Connection:
        def __init__(self, host, port, timeout):
            assert (host, port, timeout) == ("127.0.0.1", 18101, 4)

        def request(self, method, path, body, headers):
            assert method == "POST" and path == "/room-property-observation"
            assert headers["Authorization"] == "Bearer test"
            nonce = json.loads(body)["request_id"]
            assert nonce and nonce not in attempts
            attempts.append(nonce)
            self.status, self.data = replies.pop(0)

        def getresponse(self):
            return self

        def read(self, size):
            assert size == 65537
            if self.data == "changed":
                registration[0] = (2, status, employee)
            if isinstance(self.data, bytes):
                return self.data
            nonce = "wrong" if self.data == "nonce" else attempts[-1]
            ms = self.data if type(self.data) is int else 0
            return json.dumps(
                dict(sample, request_id=nonce, observed_at=(NOW + timedelta(milliseconds=ms)).isoformat())
            ).encode()

        def close(self):
            closed.append(True)

    monkeypatch.setattr(read.http.client, "HTTPConnection", Connection)
    yield attempts, replies, delays
    assert len(closed) == len(attempts)


def test_retry_only_status_with_new_nonce(case, transport):
    attempts, replies, delays = transport
    replies.extend([(503, None), (200, 7), (200, 0)])
    result = case[0](live=True)
    assert result.observed_at == NOW.isoformat() and result.readings[0].fields == (("illuminance_lux", 0),)
    assert len(attempts) == 3 and delays == [0.35, 0.7]


@pytest.mark.parametrize("response", [(503, None), (200, 1)])
def test_read_retries_bounded(case, transport, response):
    attempts, replies, delays = transport
    replies.extend([response] * 4)
    with pytest.raises(ValueError, match="fresh_read_unavailable"):
        case[0](live=True)
    assert len(attempts) == 4 and delays == [0.35, 0.7, 1.05]


@pytest.mark.parametrize(
    "response",
    [
        (403, None),
        (500, None),
        (200, "changed"),
        (200, "nonce"),
        (200, 21),
        (200, -6000),
        (200, b"null"),
        (200, b'{"x":1,"x":2}'),
        (200, b" " * 65537),
    ],
)
def test_read_never_retries_other_failures(case, transport, response):
    attempts, replies, delays = transport
    replies.append(response)
    with pytest.raises(ValueError):
        case[0](live=True)
    assert len(attempts) == 1 and not delays


def test_no_http_for_unrelated_advice(case, transport):
    run, _ = case
    assert run("开阅读灯", [("阅读灯", "on")], "write", live=True) is None
    assert run(ASK, [("阅读灯", "status")], live=True) is None
    assert not transport[0]
