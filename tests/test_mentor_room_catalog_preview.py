"""A preview archive may use another synthetic room, never supply a live request."""

import io
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

from ldm.mentor import native_power
from ldm.mentor import room_catalog_preview as client

KIT = "a" * 64
REQ = dict(schema=native_power.SCHEMA, request_id="b" * 32, synthetic_preview=True, text="查看小厅设备")


@pytest.fixture
def room(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_room_service as svc

    path = tmp_path / "room.json"
    doc = dict(
        room="小厅",
        registered_rooms=["小厅", "走廊"],
        snapshot=dict(
            devices=[
                dict(label="顶灯甲", display_name="灯带1", product_type=3, state={}),
                dict(label="墙边开关", product_type=13, state={"channel_power": {"1": None}}),
                dict(label="电机", product_type=6, state={}),
            ]
        ),
    )
    path.write_bytes(svc.encoded(doc))
    return svc, path, doc, svc.sha(path.read_bytes())


def exchange(room, monkeypatch, *, route="inventory", steps=(), keep=(), fault=None):
    svc, path, doc, pin = room
    preview = client.planner(path.parent, KIT, path, pin)
    events = []

    def answer(sock, packet):
        key = svc.session_key(KIT, pin, registered_names=True, lamp_sets=True, room_options=True)
        assert packet["kit"] == key and sock == path.parent / (key[:24] + ".sock")
        assert packet["text"] == REQ["text"] and set(packet) == {"text", "id", "kit", "schema"}
        events.append(packet)
        plan = dict(
            schema="home.turn.experiment.v1",
            mode="advice",
            executed=False,
            inference_ms=50,
            request_binding="c" * 64,
            route=route,
            steps=list(steps),
            preserve=list(keep),
        )
        if fault == "changed":
            path.write_bytes(path.read_bytes() + b" ")
        req = dict(packet, text="其他原话") if fault == "replay" else packet
        return dict(
            schema=packet["schema"],
            scheduled=False,
            cloud=False,
            batches=1,
            scope_batches=0,
            planner_ms=55,
            plan=plan,
            binding=svc.wire.digest([req, plan, 55, 1, 0]),
        )

    monkeypatch.setattr(svc.wire, "exchange", answer)
    output = io.BytesIO()
    client.serve(io.BytesIO(svc.encoded(REQ) + b"\n"), output, preview)
    assert len(events) == 1
    return json.loads(output.getvalue())


def test_catalog_rendering_is_not_the_original_demo(room, monkeypatch):
    result = exchange(room, monkeypatch)
    assert result["cloud"] is result["scheduled"] is result["executed"] is False
    body = result["message"]
    assert "3 台设备，包括灯带1、墙边开关、电机" in body
    assert all(s not in body for s in ("顶灯甲", "下班离场", "场景", "办公室"))
    step = dict(device="灯带1", operation="brightness", value=55)
    msg = exchange(room, monkeypatch, route="write", steps=[step], keep=["电机"])["message"]
    assert "55%" in msg and "电机保持不变" in msg and "初始" not in msg
    assert "小厅" in exchange(room, monkeypatch, route="stop")["message"]
    assert "未转交" in exchange(room, monkeypatch, route="mentor")["message"]


@pytest.mark.parametrize("fault", ["replay", "changed", "not_in_room", "wrong_channel", "wrong_kind"])
def test_failures_do_not_reach_a_second_planner(room, monkeypatch, fault):
    step = dict(device="灯带1", operation="on")
    if fault == "not_in_room":
        step["device"] = "射灯"
    elif fault == "wrong_channel":
        step = dict(device="墙边开关", operation="open", channel=2)
    elif fault == "wrong_kind":
        step["device"] = "电机"
    assert exchange(room, monkeypatch, route="write", steps=[step], fault=fault) == {"error": "unavailable"}


def test_no_live_requests_or_overrides(room, monkeypatch):
    svc, path, _, pin = room
    preview = client.planner(path.parent, KIT, path, pin)
    monkeypatch.setattr(svc.wire, "exchange", lambda *a: pytest.fail("unexpected scoring"))
    monkeypatch.setattr(native_power, "serve", lambda *a: pytest.fail("live dispatch"))
    source = b"".join(
        svc.encoded(data) + b"\n"
        for data in (
            dict(REQ, catalog=pin),
            dict(REQ, synthetic_preview=False),
            {"review_only": True},
            dict(REQ, kit=KIT),
        )
    )
    path.write_bytes(b"{}")
    output = io.BytesIO()
    client.serve(io.BytesIO(source + svc.encoded(REQ) + b"\n"), output, preview)
    assert list(map(json.loads, output.getvalue().splitlines())) == [{"error": "unavailable"}] * 5


@pytest.mark.parametrize("fault", ["wrong_pin", "raw_state", "markdown", "duplicate_alias", "private_id"])
def test_reject_unsafe_catalog_before_reading_messages(room, fault):
    svc, path, doc, pin = room
    row = doc["snapshot"]["devices"][0]
    if fault == "raw_state":
        row["state"]["power"] = True
    elif fault == "markdown":
        row["display_name"] = "[点这里](链接)"
    elif fault == "duplicate_alias":
        row["label"] = "电机"
    elif fault == "private_id":
        row["id"] = "private"
    path.write_bytes(svc.encoded(doc))
    with pytest.raises(ValueError):
        client.planner(path.parent, KIT, path, KIT if fault == "wrong_pin" else svc.sha(path.read_bytes()))


def test_standalone_archive_pinned_to_one_synthetic_catalog(room, tmp_path):
    from build_mentor_native import build

    svc, path, _, pin = room
    dest = tmp_path / "worker"
    dest.mkdir()
    exe = dest / "preview.pyz"
    with pytest.raises(ValueError):
        build(exe, office_catalog_preview=[KIT, "x"])
    with pytest.raises(ValueError):
        build(exe, office_catalog_preview=[KIT, pin], office_room_preview=KIT)
    digest = build(exe, office_catalog_preview=[KIT, pin])
    assert digest == build(dest / "second.pyz", office_catalog_preview=(KIT, pin))
    with ZipFile(exe) as z:
        assert pin.encode() in z.read("__main__.py")
        assert "mentor/room_delay.py" not in z.namelist()
        assert all("墙边开关".encode() not in z.read(n) for n in z.namelist())
    cmd = [
        sys.executable,
        "-I",
        "-S",
        "-B",
        str(exe),
        "--synthetic-catalog",
        str(path),
        "--directory",
        str(tmp_path),
    ]
    out = subprocess.run(cmd, input=svc.encoded(REQ) + b"\n", capture_output=True, timeout=10, check=True)
    assert json.loads(out.stdout) == {"error": "unavailable"} and out.stderr == b""
    path.write_bytes(b"{}")
    invalid = subprocess.run(cmd, input=b"", capture_output=True, timeout=10)
    assert invalid.returncode and not invalid.stdout and b"pinned synthetic room" in invalid.stderr
