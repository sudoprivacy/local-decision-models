"""Real host packaging and request binding, synthetic room only."""

import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from ldm.mentor import native_power, office_preview, room_client

KIT = "7" * 64
TEXT = "请开甲灯"
REQUEST = dict(schema=native_power.SCHEMA, request_id="f" * 32, text=TEXT, synthetic_preview=True)


@pytest.fixture
def service(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_room_service

    return home_base_room_service


def test_dependency_free_room_archive(service, tmp_path):
    from build_mentor_native import build

    path = tmp_path / "study.pyz"
    with pytest.raises(ValueError):
        build(path, office_room_preview=KIT, office_preview=True)
    with pytest.raises(ValueError):
        build(path, office_room_preview="bad")
    digest = build(path, office_room_preview=KIT)
    assert build(tmp_path / "second", office_room_preview=KIT) == digest
    cmd = [sys.executable, "-I", "-B", "-S", str(path)]
    raw = subprocess.check_output([*cmd, "--catalog"])
    assert raw == room_client.catalog_bytes()
    catalog = tmp_path / "synthetic.json"
    catalog.write_bytes(raw)
    doc = service.catalog(catalog, service.sha(raw))
    assert len(doc["snapshot"]["devices"]) == 13
    assert service._registered_names(doc)[1]["色温灯2"] == "筒灯"
    assert doc["registered_scenes"] == ["下班离场"]
    # No service listening. The strict worker must decline without trying another provider.
    result = subprocess.run(
        [*cmd, "--directory", str(tmp_path)],
        input=service.encoded(REQUEST) + b"\n",
        timeout=10,
        check=True,
        capture_output=True,
    )
    assert json.loads(result.stdout) == {"error": "unavailable"}
    assert result.stderr == b""


def _message(service, monkeypatch, steps, *, route="write", keep=(), fault=None, delay_review=False):
    pin = service.sha(room_client.catalog_bytes())
    outputs = []

    def exchange(path, req):
        key = service.session_key(KIT, pin, registered_names=True, lamp_sets=True, room_options=True)
        assert path.name == key[:24] + ".sock" and req["kit"] == key
        assert req["text"] == TEXT and req["schema"] == service.SET_SCHEMA
        assert set(req) == {"schema", "id", "kit", "text"}
        outputs.append(req)
        plan = dict(
            schema="home.turn.experiment.v1",
            mode="advice",
            executed=False,
            inference_ms=55,
            request_binding="8" * 64,
            steps=steps,
            route=route,
            preserve=list(keep),
        )
        if fault == "executed":
            plan["executed"] = True
        if fault == "drop":
            raise OSError("fixture")
        original = req if fault != "replay" else dict(req, id="9" * 32, text="另一个请求")
        n = 0 if fault == "noscore" else 1
        if n == 0:
            plan["inference_ms"] = 0
        return dict(
            schema=req["schema"],
            scheduled=fault == "scheduled",
            cloud=fault == "cloud",
            plan=plan,
            batches=n,
            scope_batches=0,
            planner_ms=70,
            binding=service.wire.digest([original, plan, 70, n, 0]),
        )

    monkeypatch.setattr(service.wire, "exchange", exchange)
    monkeypatch.setattr(office_preview, "_verified", lambda *_a, **_k: pytest.fail("fallback"))
    target = io.BytesIO()
    preview = room_client.planner(Path.cwd(), KIT, delay_review=delay_review)
    office_preview.serve(io.BytesIO(service.encoded(REQUEST) + b"\n"), target, room_preview=preview)
    assert len(outputs) == 1
    answer = json.loads(target.getvalue())
    if fault and fault != "noscore":
        assert answer == {"error": "unavailable"}
        return
    message = answer.pop("message")
    assert answer == dict(
        schema=native_power.SCHEMA,
        request_id=REQUEST["request_id"],
        synthetic_preview=True,
        cloud=False,
        executed=False,
        scheduled=False,
        binding=native_power._binding(REQUEST),
    )
    assert message.startswith("**合成房间 · 仅预览**\n\n")
    assert message.endswith("未操作设备，未创建预约。")
    assert "70 毫秒" in message and TEXT not in message
    return message


def test_only_verified_handoff_reaches_optional_reviewer(service, monkeypatch):
    from ldm.mentor import room_delay

    seen = []
    monkeypatch.setattr(room_delay, "resolve", seen.append)
    assert "未转交" in _message(service, monkeypatch, [], route="mentor")
    for fault in ("replay", "scheduled", "executed", "cloud", "drop"):
        _message(service, monkeypatch, [], route="mentor", fault=fault, delay_review=True)
    _message(service, monkeypatch, [], route="stop", delay_review=True)
    _message(service, monkeypatch, [dict(device="筒灯", operation="on")], delay_review=True)
    assert not seen
    msg = _message(service, monkeypatch, [], route="mentor", delay_review=True)
    assert seen == [TEXT] and "未能核实完整方案" in msg and "本地补充核对" in msg and "未转交" not in msg


def test_room_delay_archive_requires_opt_in(service, tmp_path):
    from zipfile import ZipFile

    from build_mentor_native import build

    path = tmp_path / "delay.pyz"
    with pytest.raises(ValueError, match="multiple_studies"):
        build(path, office_room_delay_preview=KIT, office_room_preview=KIT)
    with pytest.raises(ValueError, match="invalid_preview_digest"):
        build(path, office_room_delay_preview=KIT[:-1])
    build(path, office_room_delay_preview=KIT)
    with ZipFile(path) as z:
        assert b"delay_review=True" in z.read("__main__.py")
        assert {"mentor/room_delay.py", "mentor/pair_delay.py"} <= set(z.namelist())
    assert (
        subprocess.check_output([sys.executable, "-I", "-S", str(path), "--catalog"])
        == room_client.catalog_bytes()
    )
    old = tmp_path / "old.pyz"
    build(old, office_room_preview=KIT)
    with ZipFile(old) as z:
        assert "mentor/room_delay.py" not in z.namelist()
        assert b"delay_review" not in z.read("__main__.py")


def test_frequency_package_is_opt_in(service, tmp_path):
    from zipfile import ZipFile

    from build_mentor_native import build

    path = tmp_path / "guarded.pyz"
    with pytest.raises(ValueError, match="multiple_studies"):
        build(path, office_room_frequency_preview=KIT, office_room_delay_preview=KIT)
    with pytest.raises(ValueError, match="invalid_preview_digest"):
        build(path, office_room_frequency_preview=KIT[:-1])
    build(path, office_room_frequency_preview=KIT)
    with ZipFile(path) as z:
        assert b"delay_review=True, timeline=True" in z.read("__main__.py")
    basic = tmp_path / "basic.pyz"
    build(basic, office_room_delay_preview=KIT)
    with ZipFile(basic) as z:
        assert b"timeline" not in z.read("__main__.py")


@pytest.mark.parametrize("fault", ["replay", "cloud", "scheduled", "executed", "drop"])
def test_no_fallback(service, monkeypatch, fault):
    _message(service, monkeypatch, [dict(device="筒灯", operation="on")], fault=fault)


@pytest.mark.parametrize(
    "invalid",
    [
        dict(device="楼上的灯", operation="on"),
        dict(device="移动照度传感器2", operation="off"),
        dict(device="开关面板1", operation="open", channel=2),
        dict(device="窗帘1", operation="brightness", value=80),
        dict(device="灯带1", operation="brightness", value=0),
        dict(device="筒灯", operation="on", extra="fake"),
    ],
)
def test_never_show_partial_plan(service, monkeypatch, invalid):
    _message(service, monkeypatch, [dict(device="射灯", operation="off"), invalid], fault="bad_step")


@pytest.mark.parametrize(
    ("route", "step", "expected"),
    [
        ("inventory", None, "13 台设备"),
        ("mentor", None, "未转交"),
        ("stop", None, "本次未生成操作计划。当前只预览「办公室」里的设备。如需操作"),
        ("read", dict(device="移动照度传感器1", operation="lux"), "查询移动照度传感器1的照度"),
        ("read", dict(device="移动照度传感器2", operation="motion"), "移动检测结果"),
        ("read", dict(device="筒灯", operation="status"), "查询筒灯的状态"),
        ("write", dict(device="灯带2", operation="kelvin", value=4200), "色温调到 4200 K"),
        ("write", dict(device="射灯", operation="brightness", value=50), "亮度调到 50%"),
        ("write", dict(device="下班离场", operation="run"), "运行「下班离场」"),
        ("write", dict(device="窗帘1", operation="position", value=0), "位置调到 0%"),
        ("write", dict(device="窗帘1", operation="halt"), "让窗帘1停止移动"),
        ("write", dict(device="双路继电器1", operation="open", channel=2), "断开双路继电器1的第 2 路触点"),
        ("write", dict(device="开关面板1", operation="close", channel=1), "闭合开关面板1的第 1 路触点"),
        ("write", dict(device="双路继电器2", operation="backlight_off"), "关闭双路继电器2自身背光"),
    ],
)
def test_echo_only_checked_goals(service, monkeypatch, route, step, expected):
    msg = _message(service, monkeypatch, [step] if step else [], route=route)
    assert "本地 9B 基模" in msg and expected in msg
    if route == "read":
        assert "没有读取现场数据" in msg


def test_preserve_dark_and_not_scored(service, monkeypatch):
    msg = _message(service, monkeypatch, [dict(device="筒灯", operation="on")], keep=("射灯",))
    assert "计划打开筒灯，射灯保持不变。" in msg
    msg = _message(
        service,
        monkeypatch,
        [dict(device="灯带1", operation="brightness", value=22), dict(device="筒灯", operation="off")],
    )
    assert "亮度调到 22%，关闭筒灯" in msg and "不能按原计划执行" in msg
    msg = _message(service, monkeypatch, [], route="stop", fault="noscore")
    assert "本地目录核对" in msg and "9B" not in msg


def test_mixed_worker_keeps_non_preview_protocol(service, monkeypatch):
    def original(source, sink):
        assert json.loads(source.read()) == {"review_only": True}
        sink.write(b'{"test":true}\n')

    monkeypatch.setattr(native_power, "serve", original)
    target = io.BytesIO()
    stream = b'{"review_only":true}\n' + service.encoded(dict(REQUEST, kit=KIT)) + b"\n"
    office_preview.serve(io.BytesIO(stream), target, room_preview=lambda _: pytest.fail("untrusted kit"))
    assert list(map(json.loads, target.getvalue().splitlines())) == [{"test": True}, {"error": "unavailable"}]
    with pytest.raises(ValueError):
        office_preview.synthetic_response(REQUEST, pair_planner=lambda _: None, room_preview=lambda _: "")
