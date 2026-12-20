"""No real model, account, device, or outward connection."""
import http.client
import io
import json
import os
import threading
from email.message import Message
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.office_chat_pair import allow_room_followup, build

PATH = "/v1/chat/completions"
CATALOG = "residential.scene.catalog.v1"
ROOM = "residential.room.lamp_goals.v1"


def eligible():
    headers = Message()
    for k, v in {"Host": "localhost", "Authorization": "test", "Connection": "keep-alive"}.items():
        headers[k] = v
    return SimpleNamespace(headers=headers, command="POST", path=PATH,
                           request_version="HTTP/1.1", protocol_version="HTTP/1.0")


def can_pair(request, **kwargs):
    return allow_room_followup(request, **{"status": 200, "schema": CATALOG, "streaming": False, **kwargs})


def test_binding_and_non_catalog_results():
    with pytest.raises(ValueError, match="unreviewed"):
        build(b"example")
    assert can_pair(eligible())
    assert not can_pair(eligible(), status=503)
    assert not can_pair(eligible(), schema=ROOM)
    assert not can_pair(eligible(), streaming=True)


@pytest.mark.parametrize("attr,value", [
    ("path", "/booking" + PATH), ("command", "GET"), ("request_version", "HTTP/1.0"),
    ("protocol_version", "HTTP/1.1"), ("_paired_once", True),
])
def test_response_can_only_extend_one_request(attr, value):
    item = eligible()
    setattr(item, attr, value)
    assert not can_pair(item)


@pytest.mark.parametrize("header", [
    "Authorization", "Host", "Connection", "Expect", "Upgrade", "Proxy-Connection", "Trailer",
])
def test_ambiguous_headers_do_not_extend_connection(header):
    item = eligible()
    item.headers[header] = "extra"
    assert not can_pair(item)


def body(schema):
    return json.dumps(dict(model="home-decision-9b", stream=False, messages=[
        {"role": "system", "content": schema + "\n{}"}, {"role": "user", "content": "sample"}
    ])).encode()


@pytest.fixture
def pair_server(tmp_path):
    original = os.getenv("LDM_REVIEWED_CHAT_ADAPTER")
    if not original:
        pytest.skip("Set LDM_REVIEWED_CHAT_ADAPTER to the separately delivered adapter")
    src = build(Path(original).read_bytes())
    namespace = {"__name__": "paired_chat_fixture"}
    exec(compile(src, "<fixture>", "exec"), namespace)
    calls = []

    def reply(request, timeout):
        calls.append(json.loads(request.data))
        result = io.BytesIO(json.dumps({"n": len(calls)}).encode())
        result.status, result.headers = 200, Message()
        return result

    config = tmp_path / "synthetic.json"
    config.write_text(json.dumps({"auth_modes": {"api-key": {"sudorouter": {
        "baseUrl": "http://127.0.0.1:3000/v1", "apiKey": "test-only"
    }}}}))
    with ThreadingHTTPServer(("127.0.0.1", 0), namespace["Handler"]) as server:
        server.opener = SimpleNamespace(open=reply)
        server.router_config = config
        server.auth = b"Bearer sample"
        server.mentor_auth = b"Bearer mentor"
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .02})
        thread.start()
        conn = http.client.HTTPConnection(*server.server_address, timeout=3)
        try:
            yield conn, calls
        finally:
            conn.close()
            server.shutdown()
            thread.join()


def request(conn, schema=CATALOG, auth="sample", connection="keep-alive", path=PATH):
    headers = {"Connection": connection, "Authorization": "Bearer " + auth, "Content-Type": "application/json"}
    conn.request("POST", path, body(schema), headers)
    response = conn.getresponse()
    return response.status, response.version, json.loads(response.read())


@pytest.mark.parametrize("second", [CATALOG, ROOM])
def test_only_one_more_call_and_no_replay(pair_server, second):
    conn, calls = pair_server
    assert request(conn) == (200, 11, {"n": 1})
    assert conn.sock is not None
    original = conn.sock
    assert request(conn, second) == (200, 10, {"n": 2})
    assert conn.sock is None and original.fileno() == -1
    assert [c["messages"][0]["content"].splitlines()[0] for c in calls] == [CATALOG, second]


@pytest.mark.parametrize("auth,path", [("unknown", PATH), ("mentor", PATH), ("sample", "/booking" + PATH)])
def test_second_post_still_needs_its_own_route_authorization(pair_server, auth, path):
    conn, calls = pair_server
    assert request(conn)[0] == 200
    assert request(conn, ROOM, auth=auth, path=path)[0] == 401
    assert conn.sock is None and len(calls) == 1


@pytest.mark.parametrize("schema,connection", [(ROOM, "keep-alive"), (CATALOG, "close")])
def test_independent_routes_and_close_requested(pair_server, schema, connection):
    conn, calls = pair_server
    assert request(conn, schema, connection=connection) == (200, 10, {"n": 1})
    assert conn.sock is None and len(calls) == 1


@pytest.mark.parametrize("key", ["Content-Length", "Transfer-Encoding"])
def test_invalid_framing_does_not_reach_scorer(pair_server, key):
    conn, calls = pair_server
    payload = body(CATALOG)
    conn.putrequest("POST", PATH)
    conn.putheader("Content-Type", "application/json")
    conn.putheader("Authorization", "Bearer sample")
    conn.putheader("Connection", "keep-alive")
    conn.putheader("Content-Length", str(len(payload)))
    conn.putheader(key, "chunked" if key == "Transfer-Encoding" else str(len(payload)))
    conn.endheaders(payload)
    response = conn.getresponse()
    assert response.status == 400 and response.read()
    assert not calls and conn.sock is None
