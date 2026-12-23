"""Socket timing tests use the pinned field implementation on loopback only."""

import hashlib
import json
import os
import socket
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def field_cli(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "packaging/office-windows"))
    import field_cli

    return field_cli


@pytest.fixture
def native(monkeypatch):
    path = os.environ.get("LDM_NAMED_FIELD_ARCHIVE")
    if not path:
        pytest.skip("requires the commissioned lamp release")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from site_field_process import NAMED_LAMP_RELEASE

    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == NAMED_LAMP_RELEASE
    field = ModuleType("ldm.commissioned_exchange")
    field.__package__ = "ldm"
    with zipfile.ZipFile(path) as bundle:
        exec(compile(bundle.read("ldm/yeelight.py"), "ldm/yeelight.py", "exec"), field.__dict__)
    return field


@pytest.mark.parametrize("mode", ["normal", "connect", "first_receive", "finish", "rejected", "timeout"])
def test_original_wire_once(field_cli, native, monkeypatch, mode):
    request = {"id": 73, "method": "gateway_set.prop", "nodes": []}
    packets = []
    real_connect = socket.create_connection

    def dial(endpoint, timeout):
        if mode == "connect":
            time.sleep(.075)
        return real_connect(endpoint, timeout)

    monkeypatch.setattr(socket, "create_connection", dial)
    before = sys.getprofile()
    with socket.socket() as listener, ThreadPoolExecutor(max_workers=1) as pool:
        listener.bind(("127.0.0.1", 0))
        listener.listen(2)
        listener.settimeout(2)

        def serve():
            conn, _ = listener.accept()
            with conn:
                conn.settimeout(1)
                stream = conn.makefile("rb")
                with stream:
                    packets.append(json.loads(stream.readline()))
                    if mode == "timeout":
                        assert stream.read() == b""
                        return
                    if mode == "finish":
                        conn.sendall(b'{"id":70,"result":"ok"}\r\n{"id":73,')
                        time.sleep(.075)
                        conn.sendall(b'"result":"ok"}\r\n')
                    elif mode == "rejected":
                        conn.sendall(b'{"id":73,"error":"denied"}\r\n')
                    else:
                        if mode == "first_receive":
                            time.sleep(.075)
                        conn.sendall(b'{"id":73,"result":"ok"}\r\n')
                    assert stream.read() == b""

        pending = pool.submit(serve)
        wire = field_cli._ExchangeClock(native.exchange)
        start = time.monotonic()
        args = native.exchange, *listener.getsockname(), request, .2 if mode == "timeout" else 1.5
        if mode in {"rejected", "timeout"}:
            with pytest.raises(native.DomainError, match="gateway_" + ("request_rejected" if mode == "rejected" else mode)):
                wire.measure(*args)
        else:
            assert wire.measure(*args) == {"id": 73, "result": "ok"}
        end = time.monotonic()
        assert sys.getprofile() is before
        pending.result(timeout=3)
        assert packets == [request]
        listener.setblocking(False)
        with pytest.raises(BlockingIOError):
            listener.accept()
    spans = wire.split(start, start, end)
    if mode == "timeout":
        assert spans is None
    else:
        assert set(spans) == {"setup", "connect", "send", "first_receive", "finish"}
        assert all(type(v) is int and v >= 0 for v in spans.values())
        assert sum(spans.values()) == round((end - start) * 1000)
        if mode in {"connect", "first_receive", "finish"}:
            assert spans[mode] >= 74


@pytest.mark.parametrize("mode", ["existing", "unavailable", "no_socket", "raises"])
def test_measurement_never_retries_or_replaces_a_hook(field_cli, monkeypatch, mode):
    calls = []

    def exchange(*args):
        calls.append(args)
        if mode == "raises":
            raise OSError("interrupted")
        return 47

    def profiler(*_):
        pass

    def unavailable(*_):
        raise RuntimeError("unavailable")

    prev = sys.getprofile()
    try:
        if mode == "existing":
            sys.setprofile(profiler)
        if mode == "unavailable":
            monkeypatch.setattr(sys, "setprofile", unavailable)
        meter = field_cli._ExchangeClock(exchange)
        args = (1, 2, 3, 4)
        if mode == "raises":
            with pytest.raises(OSError, match="interrupted"):
                meter.measure(exchange, *args)
        else:
            assert meter.measure(exchange, *args) == 47
        assert meter.split(0, 0, 1) is None and calls == [args]
        assert sys.getprofile() is (profiler if mode == "existing" else prev)
    finally:
        if mode == "existing":
            sys.setprofile(prev)


def test_restricted_frame_does_not_cancel_the_request(field_cli, monkeypatch):
    requests = []

    def exchange(*args):
        requests.append(args)
        return 47

    def denied(*_):
        raise PermissionError("audit hook")

    meter = field_cli._ExchangeClock(exchange)
    monkeypatch.setattr(meter, "_observe", denied)
    before = sys.getprofile()
    assert meter.measure(exchange, "host", 1, {}, 2) == 47
    assert sys.getprofile() is before
    assert len(requests) == 1
    assert meter.disabled and meter.split(0, 0, 1) is None


def test_boundaries_are_rounded_once_and_ambiguous_samples_omitted(field_cli):
    meter = field_cli._ExchangeClock(time.monotonic)
    meter.points = list(zip(["call", "return", "c_call", "c_return", "first_receive"],
                            [10.0014, 10.0019, 10.0023, 10.0029, 10.0034]))
    assert meter.split(10, 10.0006, 10.0036) == dict(setup=0, connect=1, send=1, first_receive=0, finish=1)
    assert meter.split(10, 10.002, 10.0036) is None
    meter.points.append(("c_call", 10.0035))
    assert meter.split(10, 10.0006, 10.0036) is None
