import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from ldm.yeelight_room import _FinalLampCheck
from scripts import measure_office_read_link as link


@pytest.fixture
def harness(monkeypatch):
    open_sockets = []
    events = []
    state = SimpleNamespace(power=False, duplicate=False, bad_value=False, invalid=False, notice=b"")

    class Stub:
        def __init__(self, address, timeout):
            assert address == ("127.0.0.1", 65443) and 0 < timeout <= 3
            self.ended = False
            self.incoming = b""
            open_sockets.append(self)

        def close(self):
            self.ended = True

        def settimeout(self, value):
            assert 0 < value <= 3

        def sendall(self, data):
            assert not self.ended
            q = json.loads(data)
            events.append(q["method"])
            x = {"id": q["id"]}
            if q["method"] == "gateway_get.topology":
                x["method"] = "gateway_post.topology"
                x["nodes"] = [{"id": 16}]
            else:
                assert q["method"] == "gateway_get.node" and q["params"] == {"id": 16}
                assert events[-2] == "validated"
                if state.bad_value:
                    state.power = 0
                row = dict(id=16, n="private", o=not state.invalid, pt=3,
                           params=dict(p=state.power, l=75, ct=3300))
                x["nodes"] = [row, row] if state.duplicate else [row]
            self.incoming = json.dumps(x).encode() + b"\r\n"
            if q["method"] == "gateway_get.topology":
                self.incoming += state.notice

        def recv(self, size):
            data = self.incoming[:size]
            self.incoming = self.incoming[size:]
            return data

    def validate(rows):
        events.append("validated")
        return rows[0]["id"]

    monkeypatch.setattr(link.socket, "create_connection", Stub)
    monkeypatch.setattr(link, "time", SimpleNamespace(monotonic=link.time.monotonic, sleep=lambda _: None))
    reader = SimpleNamespace(host="127.0.0.1", port=65443, timeout=3)
    return reader, validate, events, open_sockets, state


def test_balance_privacy_and_order(harness):
    reader, validate, events, sockets, _ = harness
    data = link.compare(lambda: reader, validate, 16, _FinalLampCheck, cycles=1)
    assert len(data) == len(set(map(tuple, data))) == 6
    assert len(sockets) == 30 and all(s.ended for s in sockets)
    assert events == ["gateway_get.topology", "validated", "gateway_get.node"] * 18
    assert "private" not in json.dumps(data) and "127.0.0.1" not in json.dumps(data)
    for i in range(3):
        assert Counter(list(row)[i] for row in data) == dict.fromkeys(link.MODES, 2)
    for row in data:
        for name, m in row.items():
            assert abs(m["total"] - sum(m[k] for k in ("connect", "topology", "between", "node"))) < 0.003
            if name == "reuse":
                assert m["second_connect"] == 0


@pytest.mark.parametrize("mode", link.MODES)
def test_invalid_topology_does_not_query_node(harness, mode):
    reader, _, events, sockets, _ = harness
    with ThreadPoolExecutor(max_workers=1) as pool, pytest.raises(ValueError, match="topology"):
        link._observe(reader, 16, lambda rows: 17, _FinalLampCheck, mode, pool)
    assert events == ["gateway_get.topology"]
    assert len(sockets) == (2 if mode == "overlap" else 1) and all(s.ended for s in sockets)


@pytest.mark.parametrize("field", ["duplicate", "invalid", "bad_value", "power"])
def test_discard_inconsistent_samples(harness, field):
    reader, validate, events, sockets, state = harness

    def verify():
        if events:
            setattr(state, field, True)
        return reader

    with pytest.raises(ValueError):
        link.compare(verify, validate, 16, _FinalLampCheck, cycles=1)
    assert all(s.ended for s in sockets)


def test_recheck_enrollment(harness):
    reader, validate, events, sockets, _ = harness

    def verify():
        if events:
            raise PermissionError
        return reader

    with pytest.raises(PermissionError):
        link.compare(verify, validate, 16, _FinalLampCheck)
    assert len(events) == 3 and all(s.ended for s in sockets)


@pytest.mark.parametrize("args", [{"cycles": True}, {"cycles": 8}, {"pause": 0}])
def test_budget(harness, args):
    reader, validate, _, sockets, _ = harness
    with pytest.raises(ValueError):
        link.compare(lambda: reader, validate, 16, _FinalLampCheck, **args)
    assert not sockets

@pytest.mark.parametrize("mode", link.MODES)
def test_notification_cannot_replace_an_explicit_response(harness, mode):
    reader, validate, events, sockets, state = harness
    state.notice = b'{"method":"gateway_post.prop","nodes":[{"params":{"p":true}}]}\r\n'
    with ThreadPoolExecutor(max_workers=1) as pool:
        nodes, _ = link._observe(reader, 16, validate, _FinalLampCheck, mode, pool)
    assert nodes[0]["params"]["p"] is False and events[-1] == "gateway_get.node"
    assert all(s.ended for s in sockets)


@pytest.mark.parametrize("notice", [
    b'{"method":"gateway_post.prop"}', b'{"method":"gateway_post.prop","error":1}\r\n',
    b'{"id":2,"nodes":[]}\r\n', b'1\r\n', b'{"method":"unknown"}\r\n',
])
def test_do_not_mix_streams_after_extra_frames(harness, notice):
    reader, validate, events, sockets, state = harness
    state.notice = notice
    with ThreadPoolExecutor(max_workers=1) as pool, pytest.raises(ValueError):
        link._observe(reader, 16, validate, _FinalLampCheck, "overlap", pool)
    assert "gateway_get.node" not in events and all(s.ended for s in sockets)
