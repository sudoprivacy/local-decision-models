"""Exercise a real scanner and a simulated enrolled reader in one private test home."""

import json
import os
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

import ldm.home_autoscan as scanner
import ldm.home_connect as onboarding
from ldm.home_mock import MockGateway
from ldm.yeelight_discovery import Discovery, Gateway


def test_owner_rights_is_not_a_standalone_principal(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from home_base_registered_room import _verify_scan_acl

    user = "S-1-5-21-100-200-300-400"
    owner_rights, system, admins = "S-1-3-4", "S-1-5-18", "S-1-5-32-544"
    rows = [
        dict(owner=principal, allow=[owner_rights, system, admins]) for principal in [user, system, admins]
    ]
    report = dict(user=user, rows=rows)
    _verify_scan_acl(report, 3)
    with pytest.raises(ValueError, match="incomplete_scan_acl"):
        _verify_scan_acl(report, 4)
    for extra in [
        dict(owner="S-1-5-21-999", allow=[owner_rights]),
        dict(owner=user, allow=[owner_rights, "S-1-1-0"]),
        dict(owner=user, allow=["S-1-3-0"]),
        dict(owner=user, allow=[]),
        dict(owner=user, allow=user),
    ]:
        with pytest.raises(ValueError):
            _verify_scan_acl(dict(user=user, rows=[*rows, extra]), 4)


@pytest.mark.skipif(os.name != "nt", reason="Windows scanner ACLs")
def test_windows_scanner_directory_and_file(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from home_base_registered_room import _protect_scan

    folder = tmp_path / "带空格的 目录"
    folder.mkdir(mode=0o700)
    item = folder / "readiness.json"
    item.write_bytes(b"{}")
    _protect_scan([folder, item])
    second = folder / "link"
    second.hardlink_to(item)
    with pytest.raises(ValueError, match="invalid_scan_path"):
        _protect_scan([folder, item])


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_registered_room as app

    root = tmp_path / "scan"
    device = Gateway("192.0.2.9", "02:00:00:00:00:09", "fictional", "14337")
    monkeypatch.setattr(onboarding, "discover_gateways", lambda **_: Discovery([device], 1))
    status = dict(
        gateway_identity=device.identity,
        room_id=201,
        port=18774,
        read_nodes=[
            dict(room_id=201, label="色温灯1", node_id=101, product_type=3),
            dict(room_id=201, label="面板", node_id=102, product_type=13),
        ],
    )
    obs = [
        dict(label="色温灯1", display_name="壁灯", product_type=3, online=True, state={"power": True}),
        dict(
            label="面板",
            display_name="开关",
            product_type=13,
            online=True,
            state={"channel_power": {"1": True}},
        ),
    ]
    web = dict(actor="test", thread="thread", status=dict(service_key="synthetic"))
    monkeypatch.setattr(app, "registration", lambda b: (1, 2, (), status, web))
    checked, calls = set(), []

    def protect(paths):
        for path in paths:
            path.lstat()
            checked.add(path.relative_to(root).as_posix())

    def read(alias=None):
        return app.observe(alias, tmp_path / "binding", discovery=root, protect=protect)

    with MockGateway() as gw:
        gw.rooms = [{"id": 201, "n": "展厅"}, {"id": 202, "n": "工作坊"}, {"id": 203, "n": "空房间"}]
        gw.nodes = [
            dict(id=101, nt=2, n="壁灯", roomid=201, pt=3, params={"p": True}),
            dict(id=102, nt=2, n="开关", roomid=201, pt=13, params={"1-sp": True}),
            dict(id=103, nt=2, n="壁灯", roomid=202, pt=3, params={"p": False}),
            dict(id=104, nt=2, n="未登记灯", roomid=201, pt=3, params={"p": False}),
        ]
        monkeypatch.setattr(onboarding, "YeelightReader", lambda *_args, **_kwargs: gw.reader())

        def refresh():
            assert scanner.scan_once(root) == 60
            assert json.loads((root / "readiness.json").read_bytes())["status"] == "ready"

        refresh()

        class Conn:
            status = 200

            def __init__(self, host, port, timeout):
                assert (host, port) == ("127.0.0.1", 18774)

            def request(self, method, endpoint, body, headers):
                assert (method, endpoint) == ("POST", "/room-observation")
                calls.append(endpoint)
                self.nonce = json.loads(body)["request_id"]

            def getresponse(self):
                return self

            def read(self, limit):
                return json.dumps(
                    dict(
                        request_id=self.nonce,
                        observed_at=datetime.now(UTC).isoformat(),
                        devices=obs,
                    )
                ).encode()

            def close(self):
                pass

        monkeypatch.setattr(app.http.client, "HTTPConnection", Conn)
        yield root, gw, status, obs, checked, calls, read, refresh
        assert gw.mock_commands_sent == 0


@pytest.mark.parametrize("alias", [None, "样板间"])
def test_all_room_names_but_only_enrolled_devices(site, alias, tmp_path):
    import home_base_replay as replay
    import home_base_room_service as service
    from home_base_prepare import encoded, sha

    root, _, status, obs, checked, calls, read, _ = site
    original = deepcopy((status, obs))
    doc = read(alias)
    assert doc["room"] == (alias or "展厅")
    assert doc["registered_rooms"] == [doc["room"], "工作坊", "空房间"]
    assert calls == ["/room-observation"] and original == (status, obs)
    assert len(doc["snapshot"]["devices"]) == 2
    assert {"readiness.json", "gateways.private.json", "home-connection-receipt.json"} <= checked
    assert {p.relative_to(root).as_posix() for p in root.rglob("*.private.json")} <= checked
    data = encoded(doc)
    for s in (
        "02:00:",
        "fictional",
        "192.0.2.",
        "未登记灯",
        "node_id",
        "room_id",
        "synthetic",
        'power":true',
    ):
        assert s.encode() not in data
    path = tmp_path / "catalog.json"
    path.write_bytes(data)
    assert service.catalog(path, sha(data)) == doc
    service._registered_names(doc)

    def score(rows):
        # Every model answer requests power on. Only the site's room list changes.
        assert "空房间" not in str(rows) and "未登记灯" not in str(rows)
        return [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0]], 1

    yes = replay.replay(dict(doc, text="打开壁灯"), score)
    assert yes["steps"] == [{"device": "壁灯", "operation": "on"}] and not yes["executed"]
    no = replay.replay(dict(doc, text="打开工作坊的壁灯"), score)
    assert no["abstained"] == "room_conflict" and no["steps"] == [] and no["preserve"] == []
    assert no["route"] == "stop" and no["executed"] is False


@pytest.mark.parametrize(
    "fault",
    [
        "wrong_site",
        "stale",
        "future",
        "missing",
        "mixed",
        "alias",
        "moved",
        "renamed",
        "changed_channels",
        "changed_group",
        "ambiguous",
        "device_collision",
    ],
)
def test_never_fall_back_to_an_incomplete_catalog(site, fault, monkeypatch):
    import home_base_registered_room as app

    root, gw, status, obs, _, calls, read, refresh = site
    ready = root / "readiness.json"
    if fault == "wrong_site":
        status["gateway_identity"] = "another"
    elif fault == "missing":
        ready.unlink()
    elif fault in {"stale", "future", "mixed"}:
        data = json.loads(ready.read_bytes())
        if fault == "mixed":
            data["read_targets"] -= 1
        else:
            key = "valid_until" if fault == "stale" else "checked_at"
            data[key] = (datetime.now(UTC) + timedelta(seconds=-60 if fault == "stale" else 1)).isoformat()
        ready.write_text(json.dumps(data), encoding="utf8")
    elif fault == "moved":
        gw.nodes[0]["roomid"] = 202
        refresh()
    elif fault == "ambiguous":
        gw.rooms[2]["n"] = "工作 坊"
        refresh()
    elif fault == "changed_channels":
        obs[1]["state"]["channel_power"]["2"] = False
    elif fault == "device_collision":
        obs[0]["display_name"] = "工作坊"
    elif fault in {"renamed", "changed_group"}:
        original = app.catalog

        def rescan(*args):
            result = original(*args)
            if fault == "renamed":
                gw.rooms[0]["n"] = "新名字"
            else:
                gw.rooms[2]["n"] = "仓库"
            refresh()
            return result

        monkeypatch.setattr(app, "catalog", rescan)
    with pytest.raises((ValueError, FileNotFoundError)):
        read("工作坊" if fault == "alias" else "样板间")
    assert len(calls) == int(fault in {"renamed", "changed_group", "device_collision", "changed_channels"})
