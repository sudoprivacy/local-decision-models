"""Bounded status retry on a fresh socket, never on a control reader."""
import ipaddress
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ldm.lan_interfaces import LanInterface
from ldm.yeelight_discovery import Gateway

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import site_lamp_status as site


def test_new_probe_defaults_to_status_only_and_can_be_disabled():
    parser = site.status_parser()
    args = ["--config", "site.json"]
    assert site.status_monitor({}, parser.parse_args(args)).repeat_status_probe
    for flags in (["--no-repeat-status-probe"], ["--no-retry-status-probe"],
                  ["--no-retry-status-probe", "--repeat-status-probe"]):
        assert not site.status_monitor({}, parser.parse_args(args + flags)).repeat_status_probe
    assert parser.parse_args(["--config", "site.json", "--repeat-status-probe"]).repeat_status_probe
    assert not site.RegisteredGatewayMonitor({}).repeat_status_probe
    with pytest.raises(ValueError):
        site.RegisteredGatewayMonitor({}, repeat_status_probe=True)


@pytest.mark.parametrize("condition", [
    "healthy", "retry", "late", "late_original", "never", "conflict", "os_error",
    "interface", "expired", "changed", "out_of_time", "normal_mode",
])
def test_repeat_after_missed_directed_retry(monkeypatch, condition):
    gateway = Gateway("10.0.0.2", "00:11:22:33:44:55", "demo", "1")
    lan = LanInterface("10.0.0.1", ipaddress.IPv4Network("10.0.0.0/24"))
    interfaces = [lan]
    clock = [0.0]
    first, retry = MagicMock(), MagicMock()
    sockets = iter((first, retry))
    cfg = dict(expires_at=9999999999, gateway_identity=gateway.identity)
    mon = site.RegisteredGatewayMonitor(cfg, retry_status_probe=True,
                                        repeat_status_probe=condition != "normal_mode")
    mon.first_scan.set()
    mon.latest = (0, gateway, None)
    scans = []
    monkeypatch.setattr(site, "time", SimpleNamespace(monotonic=lambda: clock[0], perf_counter=lambda: clock[0]))
    monkeypatch.setattr(site, "lan_interfaces", lambda _: list(interfaces))
    monkeypatch.setattr(site, "registered_gateway_reader", lambda _: scans.append(clock[0]) or "fallback")
    monkeypatch.setattr(site.socket, "socket", lambda *_: MagicMock(__enter__=lambda _: next(sockets)))

    def reply(mac=gateway.mac):
        return (f"ip:{gateway.host}\r\nmac:{mac}\r\ndid:{gateway.did}\r\npid:1".encode(),
                (gateway.host, site.DISCOVERY_PORT))

    def initial(_):
        if condition == "healthy":
            return reply()
        clock[0] += first.settimeout.call_args.args[0]
        raise TimeoutError

    def receive(_):
        if condition == "retry":
            return reply()
        if condition == "conflict":
            return reply("00:11:22:33:44:66")
        if condition == "os_error":
            raise OSError()
        if retry.recvfrom.call_count == 2 and condition in {"late", "late_original"}:
            clock[0] += 0.01 if condition == "late" else 0.045
            return reply()
        clock[0] += retry.settimeout.call_args.args[0]
        if condition == "interface":
            interfaces.clear()
        if condition == "expired":
            cfg["expires_at"] = 0
        if condition == "changed":
            mon.latest = None
        if condition == "out_of_time":
            clock[0] += .080
        raise TimeoutError

    first.recvfrom.side_effect = initial
    retry.recvfrom.side_effect = receive
    if condition in {"conflict", "os_error", "interface", "expired", "changed"}:
        with pytest.raises(OSError if condition == "os_error" else ValueError):
            mon.reader()
        assert not scans
    elif condition in {"never", "out_of_time", "normal_mode"}:
        assert mon.reader() == "fallback"
        assert scans == pytest.approx([.44 if condition == "out_of_time" else .42])
    else:
        assert mon.reader().host == gateway.host
        assert not scans
    count = 0 if condition == "healthy" else 2 if condition in {"late", "late_original", "never"} else 1
    assert retry.sendto.call_count == len(site.PROBES) * count
    assert all(c.args[1] == (gateway.host, site.DISCOVERY_PORT) for c in retry.sendto.call_args_list)
    retry.setsockopt.assert_not_called()
    if count == 2:
        assert [c.args[0] for c in retry.settimeout.call_args_list] == pytest.approx([.06, .06])
