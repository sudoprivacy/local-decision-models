"""Real loopback protocol framing with synthetic discovery. No physical gateway."""

import json
from pathlib import Path

import pytest

import ldm.home_connect as onboarding
from ldm.home_mock import MockGateway
from ldm.yeelight_discovery import Discovery, Gateway


@pytest.fixture
def scan(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_from_scan as app

    root = tmp_path / "scan"
    src, dst = tmp_path / "turns.jsonl", tmp_path / "inputs.jsonl"
    target = Gateway("192.0.2.12", "02:00:00:00:00:09", "fictional", "14337")
    monkeypatch.setattr(onboarding, "discover_gateways", lambda **_: Discovery([target], 1))
    with MockGateway() as site:
        site.rooms = [{"id": 201, "n": "合成样板间"}, {"id": 202, "n": "第二间"}]
        site.nodes = []
        for i, kind in enumerate((3, 3, 3, 3, 6, 13, 13, 13, 13, 7, 7, 138, 138, 3)):
            params = {
                3: {"p": True, "l": 84, "ct": 4321},
                6: {"cp": 64},
                7: {"1-p": False, "2-p": True},
                13: {"1-sp": True} if i < 7 else {"1-sp": True, "2-sp": False},
                138: {"luminance": 1234, "mv": True},
            }[kind]
            site.nodes.append(
                dict(
                    id=9000 + i,
                    pt=kind,
                    nt=2,
                    n="示例对象" + str(i),
                    roomid=201 if i < 13 else 202,
                    params=params,
                )
            )
        monkeypatch.setattr(onboarding, "YeelightReader", lambda *_args, **_kwargs: site.reader())
        report = onboarding.home_connect(root)
        assert site.mock_commands_sent == 0
    assert report["status"] == "read_only_connected"
    folder = root / "gateways" / report["gateways"][0]["connection_id"]
    src.write_bytes(
        app.encoded({"text": "打开示例对象2"}) + b"\n" + app.encoded({"text": "查询示例对象11的照度"})
    )
    return app, root, src, dst, folder


def test_single_room_service_freeze_matches_the_batch_without_text(scan, tmp_path):
    import home_base_room_service as service

    app, root, src, dst, _ = scan
    app.prepare(root, 201, src, dst)
    out = tmp_path / "room.json"
    report = app.freeze(root, 201, out)
    assert report == {"sha256": app.sha(out.read_bytes()), "devices": 13, "device_commands": 0}
    expected = json.loads(dst.read_bytes().splitlines()[0])
    del expected["text"]
    assert service.catalog(out, report["sha256"]) == expected
    with pytest.raises(FileExistsError):
        app.freeze(root, 201, out)
    with pytest.raises(ValueError, match="separate_private_destination_required"):
        app.freeze(root, 201, root / "catalog.json")


@pytest.mark.parametrize("fault", ["gateway", "room", "duplicate", "normalized", "unbound", "none"])
def test_only_explicit_local_scene_names_are_imported(scan, tmp_path, fault):
    app, root, src, dst, folder = scan
    scenes = tmp_path / "scenes.private.json"
    record = dict(connection_id=folder.name, room_id=201, scenes=["合成场景"])
    if fault == "gateway":
        record["connection_id"] = "mismatch"
    if fault == "room":
        record["room_id"] = 202
    if fault == "duplicate":
        record["scenes"] = ["示例对象0"]
    if fault == "normalized":
        record["scenes"] = ["示例对象０"]
    if fault == "unbound":
        record.pop("room_id")
    scenes.write_bytes(app.encoded(record))
    if fault != "none":
        with pytest.raises(ValueError):
            app.prepare(root, 201, src, dst, scenes=scenes)
        assert not dst.exists()
        return
    assert app.prepare(root, 201, src, dst, scenes=scenes)["devices"] == 13
    rows = [json.loads(row) for row in dst.read_bytes().splitlines()]
    assert all(r["registered_scenes"] == ["合成场景"] for r in rows)
    assert folder.name not in dst.read_text("utf8")


def test_scan_through_replay_stays_private(scan):
    app, root, src, dst, folder = scan
    import home_base_replay as replay

    summary = app.prepare(root, 201, src, dst)
    assert summary == {
        "requests": 2,
        "devices": 13,
        "sha256": app.sha(dst.read_bytes()),
        "device_commands": 0,
    }
    data = dst.read_text("utf8")
    for name in (
        folder.name,
        "示例对象13",
        "9000",
        "4321",
        "1234",
        "192.0.2.12",
        "Synthetic reading",
        "fictional",
    ):
        assert name not in data
    a, b = map(json.loads, data.splitlines())
    devices = a["snapshot"]["devices"]
    assert sum(len(row["state"].get("channel_power", {})) for row in devices) == 10
    assert all(p is None for row in devices for p in row["state"].get("channel_power", {}).values())
    assert b["snapshot"] == a["snapshot"]

    def score(rows):
        assert "第二间" not in str(rows)
        return [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0]], 1

    out = replay.replay(a, score)
    assert out["steps"] == [{"device": "示例对象2", "operation": "on"}] and out["executed"] is False
    with pytest.raises(FileExistsError):
        app.prepare(root, 201, src, dst)


@pytest.mark.parametrize(
    "issue",
    [
        "bad_status",
        "registry",
        "raw",
        "profile",
        "room",
        "counts",
        "override",
        "duplicate",
        "empty",
        "rescan",
    ],
)
def test_never_accept_partial_or_client_selected_catalog(scan, issue, monkeypatch):
    app, root, src, dst, folder = scan

    def change(path, alter):
        obj = json.loads(path.read_bytes())
        alter(obj)
        path.write_bytes(app.encoded(obj))

    if issue == "bad_status":
        change(root / "home-connection-receipt.json", lambda r: r.update(status="partially_connected"))
    if issue == "registry":
        change(
            root / "gateways.private.json",
            lambda r: next(iter(r["gateways"].values())).update(observed_this_run=False),
        )
    if issue == "raw":
        change(folder / "inventory.private.json", lambda r: r["topology"][1].update(roomid=202))
    if issue == "profile":
        change(folder / "profile.private.json", lambda r: r["collections"]["nodes"].pop())
    if issue == "counts":
        change(folder / "inventory.private.json", lambda r: r.update(topology_count=1))
    if issue == "override":
        src.write_bytes(src.read_bytes() + b'\n{"text":"a","room":"X"}')
    if issue == "duplicate":
        src.write_bytes(b'{"text":"a","text":"b"}')
    if issue == "empty":
        src.write_bytes(b"")
    if issue == "rescan":
        original = app._extract
        snapshots = iter([original(root, 201), original(root, 202)])
        monkeypatch.setattr(app, "_extract", lambda *_: next(snapshots))
    with pytest.raises(ValueError):
        app.prepare(root, 99 if issue == "room" else 201, src, dst)
    assert not dst.exists()
