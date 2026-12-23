"""A status-only overlap must never make the verified room less strict."""

import ipaddress
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import site_lamp_status as site

from ldm.yeelight_discovery import Gateway, LanInterface


def monitor_for(monkeypatch):
    gateway = Gateway("10.2.0.5", "mac", "did", "pid")
    config = dict(gateway_identity=gateway.identity, expires_at=time.time() + 600, node_id=1,
                  read_nodes=[dict(label="A", node_id=1, room_id=9, product_type=3)])
    monitor = site.RegisteredGatewayMonitor(config, track_interfaces=True, retry_status_probe=True)
    lan = LanInterface("10.2.0.7", ipaddress.IPv4Network("10.2.0.0/24"))
    networks = [lan]
    monkeypatch.setattr(monitor, "monitored_interfaces", lambda: tuple(networks))
    monitor.first_scan.set()
    monitor.latest = (time.monotonic(), gateway, (lan,))
    return monitor, gateway, networks


def inventory(version):
    name = f"lamp{version}"
    return ([dict(nt=2, id=1, roomid=9, n=name)],
            [dict(nt=2, id=1, n=name, pt=3, o=True, params={"p": version > 1})])


@pytest.mark.parametrize("fault", ["none", "different_host", "different_port", "withdrawn", "moved",
                                   "expired", "stale", "refused", "changed_network", "partial", "failed_probe"])
def test_room_check_overlaps_but_does_not_publish_before_verification(monkeypatch, fault):
    monitor, gw, networks = monitor_for(monkeypatch)
    wait = threading.Barrier(2, timeout=2)
    done = threading.Event()
    changes = []

    def read(reader):
        assert reader.host == gw.host and reader.timeout == 0.35
        wait.wait()
        if fault == "refused":
            raise ValueError("refused")
        if fault == "partial":
            raise site.GatewayReadInterrupted("missing")
        return inventory(1)

    def probe(**kwargs):
        wait.wait()
        done.set()
        if fault == "failed_probe":
            raise OSError("offline")
        if fault == "expired":
            monitor.config["expires_at"] = 0
        if fault == "withdrawn":
            monitor.latest = None
        if fault == "moved":
            monitor.latest = time.monotonic(), Gateway(gw.host, "other", "other", "pid"), tuple(networks)
        if fault == "stale":
            monitor.latest = time.monotonic() - 5, gw, tuple(networks)
        if fault == "changed_network":
            networks.clear()
        if fault == "partial":
            raise ValueError("identity failed too")
        return site.YeelightReader("10.2.0.6" if fault == "different_host" else gw.host,
                                   4200 if fault == "different_port" else 65443)

    original = site._describe_devices

    def describe(*args, **kwargs):
        assert done.is_set()
        changes.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(site, "_describe_devices", describe)
    monkeypatch.setattr(site, "room_collections", read)
    monkeypatch.setattr(monitor, "reader", probe)
    if fault == "none":
        sample = site.parallel_room_observation(monitor.config, monitor, include_backlight=True, timings={})
        assert sample["devices"][0]["display_name"] == "lamp1"
        assert changes == [1]
    else:
        with pytest.raises((ValueError, OSError)):
            site.parallel_room_observation(monitor.config, monitor, include_backlight=True, timings={})
        assert done.is_set() and not changes


@pytest.mark.parametrize("fault", ["wrong_config", "untracked", "ambiguous", "expired", "old", "not_seen"])
def test_ineligible_start_makes_no_requests(monkeypatch, fault):
    monitor, gw, networks = monitor_for(monkeypatch)
    config = monitor.config
    if fault == "wrong_config":
        config = config.copy()
    elif fault == "untracked":
        monitor.track_interfaces = False
    elif fault == "ambiguous":
        networks.append(networks[0])
        monitor.latest = time.monotonic(), gw, tuple(networks)
    elif fault == "expired":
        config["expires_at"] = 0
    elif fault == "old":
        monitor.latest = time.monotonic() - 8, gw, tuple(networks)
    else:
        monitor.latest = None
    probe, room = Mock(), Mock()
    monkeypatch.setattr(monitor, "reader", probe)
    monkeypatch.setattr(site, "room_collections", room)
    with pytest.raises(ValueError):
        site.parallel_room_observation(config, monitor, include_backlight=False, timings={})
    probe.assert_not_called()
    room.assert_not_called()


@pytest.mark.parametrize("change", ["slow", "discovery", "moved", "interrupted", "deadline", "expired"])
def test_retry_keeps_one_budget_and_cannot_reuse_old_rows(monkeypatch, change):
    monitor, gw, _ = monitor_for(monkeypatch)
    clock = [time.monotonic()]
    monkeypatch.setattr(site, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    probe = Mock(return_value=site.YeelightReader(gw.host))
    monkeypatch.setattr(monitor, "reader", probe)
    first = inventory(1)
    if change == "moved":
        first[0][0]["roomid"] = 99

    def initial(reader):
        if reader.timeout <= 0.35:
            clock[0] += 3.01 if change == "deadline" else 0.42 if change != "discovery" else 0.05
            if change == "interrupted":
                raise site.GatewayReadInterrupted("closed")
            return first
        if change == "expired":
            monitor.config["expires_at"] = 0
        assert reader.timeout <= 2.96
        return inventory(2)

    reads = Mock(side_effect=initial)
    monkeypatch.setattr(site, "room_collections", reads)
    timings = {"discovery": 1} if change == "discovery" else {}
    if change in ("deadline", "moved", "expired"):
        with pytest.raises(ValueError):
            site.parallel_room_observation(monitor.config, monitor, include_backlight=False, timings=timings)
        assert reads.call_count == (2 if change == "expired" else 1)
    else:
        got = site.parallel_room_observation(monitor.config, monitor, include_backlight=False, timings=timings)
        assert got["devices"][0]["display_name"] == "lamp2" and "renew" in timings
        assert reads.call_count == 2 and probe.call_count == (2 if change == "interrupted" else 1)


@pytest.mark.parametrize("fault", ["none", "expired", "interrupted", "renew_slow", "renew_late"])
def test_full_discovery_does_not_spend_the_verified_read_budget(monkeypatch, fault):
    monitor, gw, _ = monitor_for(monkeypatch)
    clock = [time.monotonic()]
    monkeypatch.setattr(site, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    sampled = threading.Event()
    calls = []

    def resolve(*, timings=None):
        if timings is not None:
            assert sampled.wait(2)
            clock[0] += 3.42
            timings["discovery"] = 3000
            if fault == "expired":
                monitor.config["expires_at"] = 0
        elif fault == "renew_slow":
            # A subsequent verification must not restart the deadline.
            clock[0] += 3.1
            monitor.latest = clock[0], *monitor.latest[1:]
        return site.YeelightReader(gw.host)

    def read(reader):
        calls.append(reader.timeout)
        if len(calls) == 1:
            sampled.set()
            if fault in ("interrupted", "renew_slow"):
                raise site.GatewayReadInterrupted("closed")
        elif fault == "renew_late":
            clock[0] += 3.1
            monitor.latest = clock[0], *monitor.latest[1:]
        return inventory(len(calls))

    monkeypatch.setattr(monitor, "reader", resolve)
    monkeypatch.setattr(site, "room_collections", read)
    if fault in ("expired", "renew_slow", "renew_late"):
        with pytest.raises(ValueError):
            site.parallel_room_observation(monitor.config, monitor, include_backlight=True, timings={})
        assert len(calls) == (2 if fault == "renew_late" else 1)
    else:
        result = site.parallel_room_observation(monitor.config, monitor, include_backlight=True, timings={})
        assert result["devices"][0]["display_name"] == "lamp2"
        assert len(calls) == 2 and 2.5 < calls[1] <= 3


def test_feature_requires_explicit_opt_in():
    parse = site.status_parser().parse_args
    assert not parse(["--config", "test"]).overlap_room_probe
    assert parse(["--config", "test", "--overlap-room-probe"]).overlap_room_probe
