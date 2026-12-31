"""No installed credentials or active networks are used by these tests."""

import json
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def live(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_registered_room

    return home_base_registered_room


def room():
    lamp = dict(
        label="灯1",
        display_name="吊灯",
        online=True,
        product_type=3,
        state={"power": True, "brightness_percent": 63},
        private="secret",
    )
    panel = dict(
        label="开关1",
        display_name="门边面板",
        online=True,
        product_type=13,
        state={"channel_power": {"2": True, "1": False}},
    )
    reply = dict(
        observed_at=datetime.fromtimestamp(200, UTC).isoformat(),
        request_id="n",
        devices=[panel, lamp],
        lamp_bindings={"secret": "private"},
    )
    nodes = [
        dict(label=r["label"], room_id=1, node_id=i, product_type=r["product_type"])
        for i, r in enumerate(reply["devices"], 1)
    ]
    return dict(room_id=1, port=18774, read_nodes=nodes), reply


def test_projection(live):
    status, reply = room()
    expected = live._members(status)
    before = deepcopy(reply)
    doc = live.catalog("厅", expected, reply, "n", 199.5, 200.1)
    assert reply == before
    assert doc == dict(
        room="厅",
        registered_rooms=["厅"],
        snapshot=dict(
            devices=[
                dict(
                    label="开关1",
                    display_name="门边面板",
                    product_type=13,
                    state={"channel_power": {"1": None, "2": None}},
                ),
                dict(label="灯1", display_name="吊灯", product_type=3, state={}),
            ]
        ),
    )
    reply["devices"].reverse()
    reply["devices"][0]["state"]["power"] = False
    assert live.catalog("厅", expected, reply, "n", 199.5, 200.1) == doc


@pytest.mark.parametrize(
    "field,value",
    [
        ("room_id", 2),
        ("room_id", True),
        ("label", "灯1"),
        ("node_id", 2),
        ("node_id", False),
        ("product_type", None),
    ],
)
def test_wrong_enrollment(live, field, value):
    status, _ = room()
    status["read_nodes"][0][field] = value
    with pytest.raises(ValueError):
        live._members(status)


@pytest.mark.parametrize(
    "fault",
    [
        "offline",
        "nonce",
        "end",
        "time",
        "naive",
        "type",
        "label",
        "dup",
        "unknown",
        "alias",
        "missing",
        "invalid_channel",
        "missing_state",
    ],
)
def test_refuse_partial_catalog(live, fault):
    status, r = room()
    panel, lamp = r["devices"]
    if fault == "offline":
        lamp["online"] = 1
    if fault == "nonce":
        r["request_id"] = "n2"
    if fault == "time":
        r["observed_at"] = datetime.fromtimestamp(199, UTC).isoformat()
    if fault == "end":
        r["observed_at"] = datetime.fromtimestamp(201, UTC).isoformat()
    if fault == "naive":
        r["observed_at"] = datetime.fromtimestamp(200, UTC).replace(tzinfo=None).isoformat()
    if fault == "type":
        lamp["product_type"] = 7
    if fault == "label":
        lamp["label"] = "灯2"
    if fault == "dup":
        r["devices"] = [lamp, lamp]
    if fault == "unknown":
        panel["state"]["channel_power"]["2"] = None
    if fault == "alias":
        panel["display_name"] = "灯１"
    if fault == "missing":
        r["devices"].pop()
    if fault == "invalid_channel":
        panel["state"]["channel_power"]["7"] = True
    if fault == "missing_state":
        panel["state"] = {}
    with pytest.raises(ValueError):
        live.catalog("厅", live._members(status), r, "n", 199.5, 200.1)


@pytest.mark.parametrize("change", [True, False])
def test_status_only_fresh_read(live, monkeypatch, change):
    status, reply = room()
    web = dict(actor="test", thread="thread", status=dict(service_key="synthetic"))
    pair = [(1, 2, (), status, web), (1, 2 + int(change), (), status, web)]
    monkeypatch.setattr(live, "registration", lambda b: pair.pop(0))
    calls = []
    response = SimpleNamespace(status=200, read=lambda limit: json.dumps(reply).encode())

    class Conn:
        def __init__(self, host, port, timeout):
            assert host == "127.0.0.1" and port == 18774 and timeout == 15

        def request(self, method, endpoint, data, headers):
            assert method == "POST" and endpoint == "/room-observation"
            doc = json.loads(data)
            assert set(doc) == {"actor", "thread", "request_id"}
            reply.update(request_id=doc["request_id"], observed_at=datetime.now(UTC).isoformat())
            calls.append(endpoint)

        def getresponse(self):
            return response

        def close(self):
            calls.append("closed")

    monkeypatch.setattr(live.http.client, "HTTPConnection", Conn)
    if change:
        with pytest.raises(ValueError, match="registration_changed"):
            live.observe("厅", Path("fixture"))
    else:
        doc = live.observe("厅", Path("fixture"))
        assert len(doc["snapshot"]["devices"]) == 2
    assert calls == ["/room-observation", "closed"] and not pair


def test_duplicate_fields(live):
    with pytest.raises(ValueError, match="duplicate_field"):
        live._unique([("online", True), ("online", False)])
