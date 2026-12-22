"""Exercise the reviewed adapter without opening a port or reading any real account."""

import io
import json
import os
import urllib.error
from email.message import Message
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.office_chat_buffer import build


class Sink(io.RawIOBase):
    def __init__(self):
        self.chunks = []

    def writable(self):
        return True

    def write(self, data):
        self.chunks.append(bytes(data))
        return len(data)


class Client:
    def __init__(self, request):
        self.input = io.BytesIO(request)
        self.output = Sink()

    def settimeout(self, seconds):
        pass

    def makefile(self, mode, buffering):
        if mode == "rb":
            return self.input
        assert mode == "wb"
        return io.BufferedWriter(self.output, buffering)

    def sendall(self, data):
        self.output.write(data)


@pytest.fixture(scope="module")
def handlers():
    path = os.getenv("LDM_REVIEWED_CHAT_ADAPTER")
    if not path:
        pytest.skip("Set LDM_REVIEWED_CHAT_ADAPTER to the separately delivered adapter")
    original = Path(path).read_bytes()
    classes = []
    for source in (original, build(original)):
        ns = {"__name__": "offline_chat"}
        exec(compile(source, "<reviewed-adapter>", "exec"), ns)
        handler = ns["Handler"]
        handler.date_time_string = lambda self: "Mon, 01 Jan 2024 00:00:00 GMT"
        classes.append(handler)
    return classes


def test_unknown_source_refused():
    with pytest.raises(ValueError, match="unreviewed"):
        build(b"unrelated source")


def exchange(handler, tmp_path, verb, route, token, payload, reply_size):
    calls = []

    def open_local(request, timeout):
        calls.append((request.full_url, request.data, timeout))
        if reply_size < 0:
            raise urllib.error.HTTPError(request.full_url, 503, "unavailable", {}, None)
        result = io.BytesIO(b"W" * reply_size)
        result.status, result.headers = 200, Message()
        result.headers["Content-Type"] = "application/json"
        return result

    config = tmp_path / "router.json"
    config.write_text(json.dumps({"auth_modes": {"api-key": {"sudorouter": {
        "baseUrl": "http://127.0.0.1:3000/v1", "apiKey": "synthetic",
    }}}}))
    server = SimpleNamespace(opener=SimpleNamespace(open=open_local), router_config=config,
                             auth=b"Bearer test", mentor_auth=b"Bearer mentor")
    wire = (f"{verb} {route} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {token}\r\n"
            f"Connection: keep-alive\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(payload)}\r\n\r\n").encode() + payload
    client = Client(wire)
    instance = handler(client, ("127.0.0.1", 1), server)
    assert instance.close_connection
    return client.output.chunks, calls


def compare(handlers, tmp_path, code, *args):
    (old, upstream), (new, updated) = [exchange(h, tmp_path, *args) for h in handlers]
    assert upstream == updated
    response = b"".join(old)
    assert b"".join(new) == response
    headers, payload = response.split(b"\r\n\r\n", 1)
    assert headers.startswith(f"HTTP/1.0 {code} ".encode())
    assert f"Content-Length: {len(payload)}".encode() in headers.split(b"\r\n")
    assert b"Cache-Control: no-store" in headers
    if len(response) <= 8192:
        assert len(old) == 2 and len(new) == 1
    return payload, updated


@pytest.mark.parametrize("schema", ["residential.scene.catalog.v1", "residential.room.lamp_goals.v1"])
@pytest.mark.parametrize("length,status", [(728, 200), (1230, 200), (8192, 200), (65536, 200),
                                           (65537, 502), (-1, 503)])
def test_score_and_upstream_failure(handlers, tmp_path, schema, length, status):
    payload = json.dumps(dict(model="home-decision-9b", stream=False, messages=[
        {"role": "system", "content": schema + "\n{}"}, {"role": "user", "content": "example"}
    ])).encode()
    body, upstream = compare(handlers, tmp_path, status, "POST", "/v1/chat/completions",
                             "test", payload, length)
    assert len(upstream) == 1
    if status == 200:
        assert body == b"W" * length


@pytest.mark.parametrize("verb,path,token,status", [
    ("GET", "/v1/models", "test", 200),
    ("GET", "/booking/v1/models", "mentor", 200),
    ("GET", "/booking/v1/models", "test", 401),
    ("GET", "/v1/models", "mentor", 401),
    ("POST", "/v1/chat/completions", "unknown", 401),
    ("POST", "/v1/chat/completions", "test", 400),
    ("GET", "/unknown", "test", 404),
])
def test_routing_and_errors(handlers, tmp_path, verb, path, token, status):
    _, upstream = compare(handlers, tmp_path, status, verb, path, token, b"invalid-json", 0)
    assert not upstream
