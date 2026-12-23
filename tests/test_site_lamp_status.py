import http.client
import importlib.util
import json
import threading
import time
from datetime import datetime
from pathlib import Path

import pytest

from ldm.home_mock import MockGateway
from ldm.yeelight_discovery import Discovery, Gateway

spec = importlib.util.spec_from_file_location(
    "site_lamp_status", Path(__file__).resolve().parents[1] / "scripts/site_lamp_status.py"
)
site = importlib.util.module_from_spec(spec)
spec.loader.exec_module(site)


def test_only_status_service_defaults_to_one_directed_retry():
    parser = site.status_parser()
    config = ["--config", "site.json"]
    assert parser.parse_args(config).retry_status_probe is True
    assert parser.parse_args(config + ["--retry-status-probe"]).retry_status_probe is True
    assert parser.parse_args(config + ["--no-retry-status-probe"]).retry_status_probe is False
    assert site.RegisteredGatewayMonitor({}).retry_status_probe is False


@pytest.mark.parametrize("failed_method", [None, "gateway_get.topology", "gateway_get.node"])
def test_room_collections_reads_both_live_and_propagates_either_failure(failed_method):
    rendezvous = threading.Barrier(2, timeout=5)

    class Reader:
        def query(self, method):
            rendezvous.wait()
            if method == failed_method:
                raise OSError(method)
            return [method]

    if failed_method:
        with pytest.raises(OSError, match=failed_method):
            site.room_collections(Reader())
    else:
        assert site.room_collections(Reader()) == (["gateway_get.topology"], ["gateway_get.node"])


def test_authorized_queries_read_the_bound_gateway_each_time(monkeypatch):
    gateway = Gateway("127.0.0.1", "mock-mac", "mock-did", "mock-pid")
    found = [gateway]
    monkeypatch.setattr(site, "discover_gateways", lambda interface: Discovery(found, 1))
    with MockGateway() as mock, site.ThreadingHTTPServer(("127.0.0.1", 0), site.Handler) as server:
        mock.nodes[0]["roomid"] = 201
        monkeypatch.setattr(site, "YeelightReader", lambda host: mock.reader())
        server.auth = b"Bearer test-status-key"
        server.config = dict(
            actor="user",
            thread="thread",
            expires_at=time.time() + 120,
            gateway_identity=gateway.identity,
            node_id=101,
            room_id=201,
            product_type=mock.nodes[0]["pt"],
        )
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        request = dict(actor="user", thread="thread", request_id="a" * 32)

        def query(data, path="/lamp-status", auth="Bearer test-status-key", metrics=("observe",)):
            conn = http.client.HTTPConnection(*server.server_address, timeout=5)
            try:
                conn.request(
                    "POST",
                    path,
                    json.dumps(data).encode(),
                    {"Authorization": auth, "Content-Type": "application/json"},
                )
                response = conn.getresponse()
                body = response.read()
                header = response.getheader("Server-Timing")
                if response.status == 200:
                    samples = [entry.split(";dur=") for entry in header.split(", ")]
                    assert tuple(name for name, _ in samples) == metrics
                    assert all(float(duration) >= 0 for _, duration in samples)
                else:
                    assert header is None
                return response.status, json.loads(body) if response.status == 200 else None
            finally:
                conn.close()

        try:
            assert query(request, path="/lamp-turn")[0] == 404
            assert query(request, path="/site-observations")[0] == 403
            server.config["read_nodes"] = [
                {"label": "演示", "room_id": 201, "node_id": 101, "product_type": mock.nodes[0]["pt"]}
            ]
            code, full = query(request, path="/room-observation")
            assert code == 200 and full["request_id"] == request["request_id"]
            room_lamp, = full["devices"]
            assert room_lamp["demo_lamp"] is True and room_lamp["product_type"] == mock.nodes[0]["pt"]
            assert not ({"node_id", "gateway_identity", "room_id"} & room_lamp.keys())
            code, readings = query(request, path="/site-observations")
            assert code == 200 and readings["request_id"] == request["request_id"]
            assert [row["label"] for row in readings["devices"]] == ["演示"]
            assert "node_id" not in readings["devices"][0]
            code, names = query(request, path="/named-lamps")
            assert code == 200 and names["lamps"] == [
                {"name": mock.nodes[0]["n"], "bound": True, "online": True, "power": mock.nodes[0]["params"]["p"]}
            ]
            for index, product, wire in ((301, 13, "1-sp"), (302, 7, "1-p")):
                mock.nodes.append(dict(id=index, nt=2, roomid=201, pt=product, o=True, params={wire: True}))
                binding = dict(label=f"Device{index}", node_id=index, room_id=201, product_type=product)
                server.config["read_nodes"].append(binding)
                for raw, expected in ((False, False), (True, True), (1, None)):
                    mock.nodes[-1]["params"]["0-blp"] = raw
                    detailed = query(request, path="/site-observations")[1]["devices"][-1]["state"]
                    assert detailed["backlight_on"] is expected
                    assert detailed["channel_power"]["1"] is True
                    room = query(request, path="/room-observation")[1]["devices"][-1]
                    assert room["state"] == {"channel_power": {"1": True}}
                    extended = query(request, path="/room-property-observation")[1]["devices"][-1]
                    assert extended == {**room, "state": detailed}
                server.config["read_nodes"].pop()
                mock.nodes.pop()
            old_name = mock.nodes[1]["n"]
            mock.nodes[1]["n"] = mock.nodes[0]["n"]
            assert query(request, path="/named-lamps")[1]["lamps"] == []
            mock.nodes[1]["n"] = old_name
            server.config["read_nodes"][0]["room_id"] = 999
            assert query(request, path="/site-observations")[0] == 503
            assert query(request, auth="Bearer wrong")[0] == 403
            assert query({**request, "thread": "unbound"})[0] == 403
            assert query({**request, "node_id": 101})[0] == 400
            mock.nodes[0]["params"]["p"] = False
            code, off = query(request)
            assert code == 200 and off["online"] is True and off["power"] is False
            assert set(off) == {"request_id", "observed_at", "online", "power"}
            assert (
                off["request_id"] == request["request_id"]
                and datetime.fromisoformat(off["observed_at"]).tzinfo
            )
            server.gateway_monitor = site.RegisteredGatewayMonitor(server.config)
            server.gateway_monitor.first_scan.set()
            for verified, metrics in (
                (False, ("probe", "discovery", "resolve", "observe")),
                (True, ("probe", "resolve", "observe")),
            ):
                server.gateway_monitor.latest = (time.monotonic(), gateway)
                monkeypatch.setattr(site, "verify_gateway_address", lambda *_, ok=verified: ok)
                assert query(request, metrics=metrics)[1]["power"] is False
            del server.gateway_monitor
            mock.nodes[0]["params"]["p"] = True
            assert query({**request, "request_id": "b" * 32})[1]["power"] is True
            mock.nodes[0]["o"] = False
            assert query(request)[1]["power"] is None
            mock.nodes[0]["roomid"] = 202
            assert query(request)[0] == 503
            mock.nodes[0]["roomid"] = 201
            found.append(gateway)
            assert query(request)[0] == 503
            server.config["expires_at"] = time.time() - 1
            assert query(request)[0] == 403
            assert mock.mock_commands_sent == 0
        finally:
            server.shutdown()
            worker.join()


def test_warm_reads_verify_the_address_and_require_a_recent_unambiguous_scan(monkeypatch):
    import pytest

    gateway = Gateway("127.0.0.1", "a", "b", "1")
    policy = dict(gateway_identity=gateway.identity, expires_at=time.time() + 60)
    monitor = site.RegisteredGatewayMonitor(policy)
    monitor.first_scan.set()
    monitor.latest = (time.monotonic(), gateway)
    verified = []

    def verify(target, interface):
        verified.append(target)
        return True

    monkeypatch.setattr(site, "verify_gateway_address", verify)
    monkeypatch.setattr(site, "YeelightReader", lambda host: host)
    timings = {}
    assert monitor.reader(timings=timings) == gateway.host
    assert set(timings) == {"probe"} and timings["probe"] >= 0
    assert monitor.reader() == gateway.host
    assert verified == [gateway, gateway]
    monitor.latest = (time.monotonic() - 10, gateway)
    with pytest.raises(ValueError, match="no current"):
        monitor.reader()
    monitor.latest = (time.monotonic(), gateway)
    policy["expires_at"] = time.time() - 1
    with pytest.raises(ValueError, match="no current"):
        monitor.reader()
    assert len(verified) == 2


def test_discovery_change_in_flight_is_rejected(monkeypatch):
    import pytest

    gateway = Gateway("10.0.0.2", "a", "b", "1")
    monitor = site.RegisteredGatewayMonitor(dict(gateway_identity=gateway.identity, expires_at=time.time() + 60))
    monitor.first_scan.set()
    monitor.latest = (time.monotonic(), gateway)

    def changed(*_):
        monitor.latest = None
        return True

    monkeypatch.setattr(site, "verify_gateway_address", changed)
    with pytest.raises(ValueError, match="discovery changed"):
        monitor.reader()
    with pytest.raises(ValueError, match="ambiguous"):
        site.select_registered([gateway, Gateway(gateway.host, "c", "d", "2")], gateway.identity)
    with pytest.raises(ValueError, match="ambiguous"):
        site.select_registered([gateway, Gateway("10.0.0.9", "a", "b", "1")], gateway.identity)


def test_directed_discovery_timeout_uses_full_resolution(monkeypatch):
    gateway = Gateway("10.0.0.2", "a", "b", "1")
    policy = dict(gateway_identity=gateway.identity, expires_at=time.time() + 60)
    monitor = site.RegisteredGatewayMonitor(policy)
    monitor.first_scan.set()
    monitor.latest = (time.monotonic(), gateway)
    monkeypatch.setattr(site, "verify_gateway_address", lambda *_: False)
    monkeypatch.setattr(site, "discover_gateways", lambda interface: Discovery([Gateway("10.0.0.3","a","b","1")], 1))
    monkeypatch.setattr(site, "YeelightReader", lambda host: host)
    timings = {}
    assert monitor.reader(timings=timings) == "10.0.0.3"
    assert set(timings) == {"probe", "discovery"} and min(timings.values()) >= 0


@pytest.mark.parametrize("case,attempts", [
    ("normal", 1), ("one_miss", 2), ("both_miss", 2), ("expired", 1), ("changed_interface", 1),
    ("conflict", 1), ("error", 1), ("retry_conflict", 2), ("changed_scan", 2), ("expired_during_retry", 2),
])
def test_status_probe_checks_freshness_and_falls_back_on_timeout(monkeypatch, case, attempts):
    from ldm.lan_interfaces import LanInterface

    gateway = Gateway("10.0.0.2", "a", "b", "1")
    lan = LanInterface("10.0.0.1", site.ipaddress.IPv4Network("10.0.0.0/24"))
    interfaces = [lan]
    config = dict(gateway_identity=gateway.identity, expires_at=time.time() + 60)
    monitor = site.RegisteredGatewayMonitor(config, retry_status_probe=True)
    monitor.first_scan.set()
    monitor.latest = (time.monotonic(), gateway, None)
    rounds, scans = [], []

    def probe(candidate, interface, offsets):
        assert candidate == gateway and interface == lan
        rounds.append(offsets)
        if len(rounds) == 1:
            if case == "conflict":
                raise ValueError("conflicting identity")
            if case == "error":
                raise OSError("socket error")
            if case == "changed_interface":
                interfaces.clear()
            if case == "expired":
                config["expires_at"] = 0
            return case == "normal"
        if case == "retry_conflict":
            raise ValueError("conflicting identity")
        if case == "changed_scan":
            monitor.latest = None
        if case == "expired_during_retry":
            config["expires_at"] = 0
        return case != "both_miss"

    def discover(interface):
        scans.append(interface)
        return Discovery([Gateway("10.0.0.3", "a", "b", "1")], 1)

    monkeypatch.setattr(site, "lan_interfaces", lambda _: list(interfaces))
    monkeypatch.setattr(site, "_address_rounds", probe)
    monkeypatch.setattr(site, "discover_gateways", discover)
    timings = {}
    if case in ("normal", "one_miss", "both_miss"):
        reader = monitor.reader(timings=timings)
        assert reader.host == ("10.0.0.3" if case == "both_miss" else gateway.host)
        assert set(timings) == ({"probe", "discovery"} if case == "both_miss" else {"probe"})
    else:
        with pytest.raises(OSError if case == "error" else ValueError):
            monitor.reader(timings=timings)
    assert scans == ([None] if case == "both_miss" else [])
    assert rounds == [(0.15, 0.225, 0.3), (0.12,)][:attempts]


def test_timeout_retry_uses_a_fresh_socket_and_no_more_broadcasts(monkeypatch):
    from unittest.mock import MagicMock

    from ldm.lan_interfaces import LanInterface

    gateway = Gateway("10.0.0.2", "00:11:22:33:44:55", "demo", "1")
    lan = LanInterface("10.0.0.1", site.ipaddress.IPv4Network("10.0.0.0/24"))
    first, second = MagicMock(), MagicMock()
    clock = [0.0]

    def timeout(_):
        clock[0] += first.settimeout.call_args.args[0]
        raise TimeoutError

    first.recvfrom.side_effect = timeout
    second.recvfrom.return_value = (
        f"ip:{gateway.host}\r\nmac:{gateway.mac}\r\ndid:{gateway.did}\r\npid:1".encode(),
        (gateway.host, site.DISCOVERY_PORT),
    )
    sockets = iter((first, second))
    monkeypatch.setattr(site.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(site, "lan_interfaces", lambda _: [lan])
    monkeypatch.setattr(site.socket, "socket", lambda *_: MagicMock(__enter__=lambda _: next(sockets)))
    assert site.verify_gateway_address(gateway, None, retry_if=lambda: True)
    assert clock[0] == pytest.approx(0.3)
    second.settimeout.assert_called_once_with(pytest.approx(0.12))
    second.setsockopt.assert_not_called()
    assert [s.args for s in second.sendto.call_args_list] == [
        (packet, (gateway.host, site.DISCOVERY_PORT)) for packet in site.PROBES
    ]


@pytest.mark.parametrize("reply,expected_rounds", [
    ("first", 1), ("second", 2), ("third", 3), ("missing", 3), ("changed", 1), ("changed_third", 3),
    ("other_then_target", 3), ("duplicate_identity", 3), ("broadcast_disabled", 3),
])
def test_directed_identity_check_retries_within_budget(monkeypatch, reply, expected_rounds):
    from unittest.mock import MagicMock

    from ldm.lan_interfaces import LanInterface

    gateway = Gateway("10.0.0.2", "00:11:22:33:44:55", "demo", "1")
    lan = LanInterface("10.0.0.1", site.ipaddress.IPv4Network("10.0.0.0/24"))
    sock = MagicMock()
    clock = [0.0]
    other_replied = False
    if reply == "broadcast_disabled":
        sock.setsockopt.side_effect = OSError("broadcast disabled")

    def receive(_):
        nonlocal other_replied
        rounds = sum(call.args[1][0] == gateway.host for call in sock.sendto.call_args_list) // len(site.PROBES)
        if reply == "missing" or rounds < expected_rounds:
            clock[0] += sock.settimeout.call_args.args[0]
            raise TimeoutError
        identity = "different" if reply.startswith("changed") else gateway.did
        host = gateway.host
        if reply in ("other_then_target", "duplicate_identity") and not other_replied:
            other_replied = True
            host = "10.0.0.3"
            if reply == "other_then_target":
                identity = "other"
        packet = f"ip:{host}\r\nmac:{gateway.mac}\r\ndid:{identity}\r\npid:1"
        return packet.encode(), (host, site.DISCOVERY_PORT)

    sock.recvfrom.side_effect = receive
    monkeypatch.setattr(site.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(site, "lan_interfaces", lambda _: [lan])
    monkeypatch.setattr(site.socket, "socket", lambda *_: MagicMock(__enter__=lambda _: sock))
    if reply.startswith("changed"):
        with pytest.raises(ValueError, match="identity changed"):
            site.verify_gateway_address(gateway, None)
    elif reply == "duplicate_identity":
        with pytest.raises(ValueError, match="another address"):
            site.verify_gateway_address(gateway, None)
    else:
        assert site.verify_gateway_address(gateway, None) is (reply != "missing")
    hosts = [gateway.host] * expected_rounds
    if expected_rounds >= 2 and reply != "broadcast_disabled":
        hosts.insert(2, str(lan.network.broadcast_address))
    expected_sends = [(probe, (host, site.DISCOVERY_PORT)) for host in hosts for probe in site.PROBES]
    assert [call.args for call in sock.sendto.call_args_list] == expected_sends
    if reply == "missing":
        assert clock[0] == pytest.approx(0.3)


def test_named_turn_checks_current_state_and_gateway_scope_on_each_read(monkeypatch):
    import pytest

    gateway = Gateway("127.0.0.1", "mock-mac", "mock-did", "3")
    monitor = site.RegisteredGatewayMonitor(dict(gateway_identity=gateway.identity, expires_at=time.time() + 60))
    monitor.first_scan.set()
    monitor.latest = (time.monotonic(), gateway)
    verified = []
    monkeypatch.setattr(site, "verify_gateway_address", lambda g, interface: verified.append(g) is None)
    monkeypatch.setattr(site, "discover_gateways", lambda interface: Discovery([gateway], 2, interface_failures=1))
    node = dict(node_id=101, room_id=201, product_type=3)
    target = dict(**node, gateway_identity=gateway.identity, read_nodes=[node])
    with MockGateway() as mock:
        mock.nodes[0]["roomid"] = 201
        monkeypatch.setattr(site, "YeelightReader", lambda host: mock.reader())
        for power in (False, True):
            mock.nodes[0]["params"]["p"] = power
            assert monitor.read_named_lamps(target)["lamps"][0]["power"] is power
        mock.nodes[0]["roomid"] = 202
        with pytest.raises(ValueError, match="room"):
            monitor.read_named_lamps(target)
        for outside in (dict(gateway_identity="other"), dict(interface="other")):
            with pytest.raises(ValueError, match="incomplete"):
                monitor.read_named_lamps({**target, **outside})
        assert verified == [gateway] * 3
        assert mock.mock_commands_sent == 0


def test_actuator_monitor_rechecks_room_and_gateway_for_each_connection(monkeypatch):
    import pytest

    gateway = Gateway("10.0.0.2", "a", "b", "1")
    monitor = site.RegisteredGatewayMonitor(dict(gateway_identity=gateway.identity, expires_at=time.time()+60))
    monitor.first_scan.set()
    monitor.latest = time.monotonic(), gateway
    target = dict(gateway_identity=gateway.identity, room_id=201, node_id=101)
    checked = []
    monkeypatch.setattr(site, "verify_gateway_address", lambda g, interface: checked.append(g) is None)
    monkeypatch.setattr(site, "discover_gateways", lambda interface: Discovery([gateway], 2, interface_failures=1))
    with MockGateway() as mock:
        mock.nodes[0]["roomid"] = 201
        monkeypatch.setattr(site, "YeelightReader", lambda host: mock.reader())
        assert monitor.connect_node(target).host == mock.reader().host
        mock.nodes[0]["roomid"] = 202
        with pytest.raises(ValueError, match="room"):
            monitor.connect_node(target)
        for change in (dict(interface="other"), dict(gateway_identity="other")):
            with pytest.raises(ValueError, match="incomplete"):
                monitor.connect_node({**target, **change})
        assert checked == [gateway, gateway] and mock.mock_commands_sent == 0


@pytest.mark.parametrize("change", [
    "same", "slow", "rescan", "interfaces", "gateway", "expired", "missing", "stale_scan", "tracking_disabled",
    "changed_during_check",
])
def test_power_probe_is_short_lived_and_must_match_discovery(monkeypatch, change):
    from types import SimpleNamespace

    now = [30.0]
    monkeypatch.setattr(site, "time", SimpleNamespace(monotonic=lambda: now[0], perf_counter=lambda: now[0]))
    gateway = Gateway("10.0.0.2", "a", "b", "1")
    monitor = site.RegisteredGatewayMonitor(
        dict(gateway_identity=gateway.identity, expires_at=time.time() + 60), track_interfaces=True)
    monitor.first_scan.set()
    monitor.latest = (now[0], gateway, ("first",))
    checks = []
    monkeypatch.setattr(site, "lan_interfaces", lambda _: ["first"])
    monkeypatch.setattr(site, "verify_gateway_address", lambda g, _: checks.append(g) is None)
    probe = monitor.prepare_power_reader()
    now[0] += 0.1
    if change == "same":
        assert monitor.consume_power_reader(probe).host == gateway.host
        assert checks == [gateway]
        return
    if change == "slow":
        now[0] += 0.2
    if change == "rescan":
        monitor.latest = (now[0], gateway, ("first",))
    if change in ("slow", "rescan"):
        assert monitor.consume_power_reader(probe).host == gateway.host
        assert checks == [gateway, gateway]
        return
    if change == "interfaces":
        monkeypatch.setattr(site, "lan_interfaces", lambda _: ["changed"])
    if change == "gateway":
        monitor.latest = (now[0], Gateway("10.0.0.3", "c", "b", "1"), ("first",))
    if change == "expired":
        monitor.config["expires_at"] = 0
    if change == "missing":
        monitor.latest = None
    if change == "stale_scan":
        now[0] += 5
    if change == "changed_during_check":
        def changed(_):
            monitor.latest = None
            return ["first"]
        monkeypatch.setattr(site, "lan_interfaces", changed)
    if change == "tracking_disabled":
        monitor.track_interfaces = False
    with pytest.raises(ValueError, match="changed"):
        monitor.consume_power_reader(probe)
    assert checks == [gateway]


@pytest.mark.parametrize("change", ["same", "wrong_identity", "old", "different_network", "offline", "wrong_port",
                                    "other_host", "expired", "wrong_rows", "lost_probe", "untracked"])
def test_group_observation_joins_both_checks_before_use(monkeypatch, change):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from ldm.yeelight_room import GroupFinalSession

    gateway = Gateway("10.0.0.2", "a", "b", "1")
    monitor = site.RegisteredGatewayMonitor(dict(gateway_identity=gateway.identity, expires_at=time.time() + 60),
                                            track_interfaces=change != "untracked")
    clock = [10.]
    monkeypatch.setattr(site, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monitor.first_scan.set()
    monitor.latest = (5. if change == "old" else 10., gateway, ("eth",))
    monkeypatch.setattr(monitor, "monitored_interfaces", lambda: ("eth",))
    join = threading.Barrier(2, timeout=3)
    seen = []
    pair = (["room"], ["devices"])

    def inspect(session, reader, *, initial):
        assert reader.host == gateway.host and initial is False
        seen.append("read")
        join.wait()
        if change == "wrong_rows":
            raise OSError("read failed")
        return pair

    def probe():
        seen.append("probe")
        join.wait()
        if change == "different_network":
            monitor.latest = (10., gateway, ("new",))
        if change == "offline":
            monitor.latest = None
        if change == "expired":
            monitor.config["expires_at"] = 0
        if change == "lost_probe":
            raise ValueError("probe failed")
        host = "10.0.0.3" if change == "other_host" else gateway.host
        return site.YeelightReader(host, 123 if change == "wrong_port" else 65443)

    monkeypatch.setattr(GroupFinalSession, "sample", inspect)
    monkeypatch.setattr(monitor, "reader", probe)
    with ThreadPoolExecutor(max_workers=1) as pool:
        if change == "same":
            reader, got, observed = monitor.verified_group_room(gateway.identity, pool)
            assert got == pair and reader.host == gateway.host and observed == clock[0]
        else:
            with pytest.raises((ValueError, OSError)):
                monitor.verified_group_room("other" if change == "wrong_identity" else gateway.identity, pool)
        assert sorted(seen) == ([] if change in {"wrong_identity", "old", "untracked"} else ["probe", "read"])


def test_field_monitor_rejects_interface_changes_even_when_target_stays_reachable(monkeypatch):
    import pytest

    gateway = Gateway("10.0.0.2", "a", "b", "1")
    monitor = site.RegisteredGatewayMonitor(dict(gateway_identity=gateway.identity, expires_at=time.time() + 60),
                                            track_interfaces=True)
    monitor.first_scan.set()
    monitor.latest = (time.monotonic(), gateway, ("first",))
    current = ["first"]
    monkeypatch.setattr(site, "lan_interfaces", lambda interface: list(current))
    def verify(*_):
        current.append("second")
        return True
    monkeypatch.setattr(site, "verify_gateway_address", verify)
    with pytest.raises(ValueError, match="discovery changed"):
        monitor.reader()
    with pytest.raises(ValueError, match="interfaces changed"):
        monitor.reader()


def test_monitor_tracks_the_interfaces_in_its_discovery_scope(monkeypatch):
    gateway = Gateway("10.0.0.2", "a", "b", "1")
    config = dict(gateway_identity=gateway.identity, interface="10.0.0.1", expires_at=time.time() + 60)
    monitor = site.RegisteredGatewayMonitor(config, track_interfaces=True)
    monkeypatch.setattr(site, "lan_interfaces", lambda addr: ("office",) if addr == config["interface"]
                        else ("office", "wifi"))
    monkeypatch.setattr(site, "discover_gateways", lambda interface: Discovery([gateway], 1, 0))
    monkeypatch.setattr(site, "verify_gateway_address", lambda *args: True)
    with monitor:
        assert monitor.reader().host == gateway.host
