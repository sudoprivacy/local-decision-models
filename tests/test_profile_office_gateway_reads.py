import json
import socket
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from ldm import yeelight_room
from ldm.home_mock import MockGateway

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import profile_office_gateway_reads as probe
import site_lamp_status as site


def test_both_read_shapes_preserve_live_results_and_hide_inventory():
    with MockGateway() as gateway:
        gateway.nodes[0]["roomid"] = 201
        lamp = dict(node_id=101, room_id=201, product_type=3)
        config = dict(**lamp, read_nodes=[lamp])
        reader = gateway.reader()
        with probe.measure(reader) as timings:
            topology, nodes = site.room_collections(reader)
            expected = site.named_lamp_rows(config, topology, nodes)["lamps"]
            assert len(expected) == 1
            assert probe.ordered_inventory(reader, config) == expected
            assert len(timings) == 3
            assert gateway.mock_commands_sent == 0
        assert socket is yeelight_room.socket
        assert sorted(c["queries"][0]["kind"] for c in timings[:2]) == ["nodes", "topology"]
        assert [q["kind"] for q in timings[-1]["queries"]] == ["topology", "nodes"]
        for c in timings:
            assert set(c) == {"queries", "connect"} and c["connect"] >= 0
            for q in c["queries"]:
                assert set(q) == {"kind", "send", "chunks", "bytes", "first", "last"}
                assert q["chunks"] >= 1 and 0 <= q["first"] <= q["last"]
        assert "Synthetic" not in json.dumps(timings)


@pytest.mark.parametrize("bad", [
    b'{"id": 3, "method": "gateway_set.prop"}',
    b'{"id": 3, "method": "gateway_set.prop", "method": "gateway_get.topology"}',
    b'{"id": 3, "method": "gateway_get.node", "params": {"id": false}}',
    b'{"id": 1, "method": "gateway_get.topology"}\r\n{}',
    b'{"id": 1, "method": "gateway_get.topology", "extra": 1}',
])
def test_refuse_non_inventory_without_sending(bad):
    conn = Mock()
    with pytest.raises(ValueError):
        probe._ReadSocket(conn, {"queries": []}).sendall(bad + b"\r\n")
    conn.sendall.assert_not_called()


def test_split_response_and_interruption_keep_separate_costs(monkeypatch):
    raw = Mock()
    record = {"queries": []}
    wire = probe._ReadSocket(raw, record)
    raw.recv.side_effect = [b"one", b"two", TimeoutError()]
    times = iter([1, 1.002, 2, 2.010, 2.025, 2.100])
    monkeypatch.setattr(probe.time, "perf_counter", lambda: next(times))
    wire.sendall(b'{"id": 1, "method": "gateway_get.topology"}\r\n')
    assert wire.recv(3) == b"one" and wire.recv(3) == b"two"
    with pytest.raises(TimeoutError):
        wire.recv(3)
    assert record["queries"] == [dict(kind="topology", chunks=2, bytes=6, send=2, first=10,
                                      last=25, interrupted=100)]


def test_wrong_room_aborts_without_node_query_and_releases_transport():
    with MockGateway() as gateway:
        reader = gateway.reader()
        with pytest.raises(ValueError, match="room"), probe.measure(reader) as timings:
            probe.ordered_inventory(reader, dict(node_id=101, room_id=201))
        assert yeelight_room.socket is socket
        assert len(timings) == len(timings[0]["queries"]) == 1
        assert timings[0]["queries"][0]["kind"] == "topology"
        assert not gateway.mock_commands_sent


def test_cannot_change_registration_endpoint_or_overlap():
    with MockGateway() as gateway:
        reader = gateway.reader()
        with probe.measure(reader) as timings:
            with pytest.raises(ValueError, match="endpoint"):
                yeelight_room.socket.create_connection(("127.0.0.1", 0), 1)
            with pytest.raises(RuntimeError, match="overlapping"), probe.measure(reader):
                pytest.fail()
        assert not timings
        assert yeelight_room.socket is socket
