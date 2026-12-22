"""The first window carries untrusted LAN advertisements only, never control authority."""

import importlib.util
import ipaddress
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import ldm
from ldm import lan_interfaces, lan_probe, yeelight_discovery
from ldm.contracts import DomainError
from ldm.lan_interfaces import LanInterface

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
site = importlib.import_module("site_lamp_status")
native = importlib.import_module("site_field_process")
NAMED_LAMP_RELEASE = native.NAMED_LAMP_RELEASE
SINGLE_LAMP_RELEASE = native.SINGLE_LAMP_RELEASE

spec = importlib.util.spec_from_file_location("field_first", ROOT / "packaging/office-windows/field_cli.py")
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
LAN = LanInterface("192.168.56.22", ipaddress.ip_network("192.168.56.0/24"))
HOST = "192.168.56.10"
IDENTITY = "02:00:00:00:00:10/fixture"
MAC = IDENTITY.split("/")[0]


def advertisement(ip=HOST, did="fixture"):
    packet = f"ip:{ip}\r\nmac:{MAC}\r\ndid:{did}\r\npid:10\r\n"
    return packet.encode(), ip, LAN


@pytest.fixture
def registered(monkeypatch, tmp_path):
    monkeypatch.setattr(ldm, "__path__", list(ldm.__path__))
    monkeypatch.setattr(yeelight_discovery, "lan_interfaces", lambda: [LAN])
    monkeypatch.setattr(site, "lan_interfaces", lambda _: [LAN])
    monkeypatch.setattr(lan_interfaces, "lan_interfaces", lambda: [LAN])
    grant = tmp_path / "registration.json"
    grant.write_text(json.dumps({"expires_at": time.time() + 300, "gateway_identity": IDENTITY}))
    return grant


def test_warmup_runs_concurrently_and_only_on_reviewed_native_worker(monkeypatch, registered):
    barrier = threading.Barrier(2, timeout=5)

    def window():
        barrier.wait()
        return "initial"

    def load(name):
        assert name == "ldm.lamp_control"
        barrier.wait()
        return "native"

    monkeypatch.setattr(lan_probe, "first_window", window)
    monkeypatch.setattr(worker, "importlib", SimpleNamespace(import_module=load))
    field, initial = worker.load_resident(NAMED_LAMP_RELEASE, registered)
    assert field == "native" and initial == (json.loads(registered.read_bytes()), "initial")
    monkeypatch.setattr(lan_probe, "first_window", lambda: pytest.fail("legacy warm-up"))
    monkeypatch.setattr(worker, "importlib", SimpleNamespace(import_module=lambda _: "old"))
    assert worker.load_resident(SINGLE_LAMP_RELEASE, registered) == ("old", None)


def test_group_preload_only_imports_code(monkeypatch):
    modules = []
    monkeypatch.setattr(worker, "importlib", SimpleNamespace(import_module=modules.append))
    worker._preload_group_modules()
    assert modules == ["site_lamp_turn", "lamp_score_receipt", "group_lamp_power"]


def test_preload_inside_discovery_only_for_repeatable_named_worker(monkeypatch, registered):
    started = threading.Event()
    warmed = threading.Event()
    calls = []

    def window():
        started.set()
        assert warmed.wait(timeout=5)
        return "unaltered"

    def preload():
        assert started.wait(timeout=5)
        calls.append("preload")
        warmed.set()

    enrollment = json.loads(registered.read_bytes())
    enrollment.update(grant_mode="repeatable", grant="fixed", actor="employee", thread="thread",
                      web_score_key_file="never-read-during-import")
    registered.write_text(json.dumps(enrollment))
    monkeypatch.setattr(worker, "_preload_group_modules", preload)
    monkeypatch.setattr(lan_probe, "first_window", window)
    monkeypatch.setattr(worker, "importlib", SimpleNamespace(import_module=lambda _: "native"))
    assert worker.load_resident(NAMED_LAMP_RELEASE, registered) == ("native", (enrollment, "unaltered"))
    assert worker.load_resident(SINGLE_LAMP_RELEASE, registered) == ("native", None)
    for missing in ("actor", "thread", "grant_mode", "grant", "web_score_key_file"):
        partial = dict(enrollment)
        del partial[missing]
        registered.write_text(json.dumps(partial))
        assert worker.load_resident(NAMED_LAMP_RELEASE, registered)[1] == (partial, "unaltered")
    assert calls == ["preload"]


def test_preload_must_not_mask_a_grant_change(monkeypatch, registered):
    enrollment = json.loads(registered.read_bytes())
    enrollment.update(grant_mode="repeatable", grant="fixed", actor="employee", thread="thread",
                      web_score_key_file="never-read-during-import")
    registered.write_text(json.dumps(enrollment))
    monkeypatch.setattr(lan_probe, "first_window", lambda: "old")
    monkeypatch.setattr(worker, "importlib", SimpleNamespace(import_module=lambda _: "native"))
    monkeypatch.setattr(worker, "_preload_group_modules",
                        lambda: registered.write_text(json.dumps(dict(enrollment, thread="other"))))
    with pytest.raises(ValueError, match="Registration changed"):
        worker.load_resident(NAMED_LAMP_RELEASE, registered)


@pytest.mark.parametrize("changed", ["expired", "revoked", "new", "failed"])
def test_no_unverified_startup_observation(monkeypatch, registered, changed):
    field = SimpleNamespace(DomainError=DomainError)
    monkeypatch.setattr(worker, "importlib", SimpleNamespace(import_module=lambda _: field))
    if changed == "expired":
        registered.write_text('{"expires_at":1}')

    def window():
        if changed == "failed":
            raise DomainError("gateway_discovery_unavailable")
        assert changed != "expired"
        registered.write_text(json.dumps({"expires_at": 1 if changed == "revoked" else time.time() + 120}))
        return "unusable"

    monkeypatch.setattr(lan_probe, "first_window", window)
    if changed == "failed":
        assert worker.load_resident(NAMED_LAMP_RELEASE, registered)[1][1] is None
    else:
        with pytest.raises(ValueError, match="registration|Registration"):
            worker.load_resident(NAMED_LAMP_RELEASE, registered)


@pytest.mark.parametrize("fault", ["interface", "partial", None])
def test_collection_keeps_full_deadline_and_checks_every_interface(monkeypatch, registered, fault):
    results = iter(([LAN], [] if fault == "interface" else [LAN]))
    monkeypatch.setattr(lan_interfaces, "lan_interfaces", lambda: next(results))

    def receive(interfaces, timeout, consume):
        assert timeout == 3.0 and interfaces == (LAN,)
        consume(*advertisement())
        return int(fault == "partial")

    monkeypatch.setattr(lan_probe, "probe_interfaces", receive)
    if fault:
        with pytest.raises(ValueError):
            lan_probe.first_window()
    else:
        _, interfaces, packets = lan_probe.first_window()
        assert interfaces == (LAN,) and packets == [advertisement()]


@pytest.mark.parametrize("fault", [
    "future", "expired", "foreign", "ambiguous", "alias", "other_network", "denied", "moved",
    "protocol", "flood", "many", "disabled", "scoped", "empty", "bad", None,
])
def test_only_one_current_unambiguous_full_window_can_feed_the_monitor(registered, monkeypatch, fault):
    cfg = json.loads(registered.read_bytes())
    stamp = time.monotonic() + {"expired": -6, "future": 5}.get(fault, 0)
    packets = [advertisement(), advertisement()]
    if fault == "foreign":
        packets = [advertisement(did="foreign")]
    if fault == "ambiguous":
        packets.append(advertisement(ip="192.168.56.11"))
    if fault == "alias":
        packets.append(advertisement(did="alias"))
    if fault == "other_network":
        monkeypatch.setattr(yeelight_discovery, "lan_interfaces", lambda: [])
    if fault == "denied":
        cfg["expires_at"] = 1
    if fault == "moved":
        monkeypatch.setattr(site, "lan_interfaces", lambda _: [])
    if fault == "protocol":
        monkeypatch.setattr(yeelight_discovery, "DISCOVERY_PORT", 1)
    if fault == "flood":
        packets = [advertisement()] * (lan_probe.MAX_DATAGRAMS + 1)
    if fault == "many":
        packets += [advertisement(ip=f"192.168.56.{i+40}", did=str(i)) for i in range(16)]
    if fault == "scoped":
        cfg["interface"] = LAN.address
    if fault == "empty":
        packets = []
    if fault == "bad":
        packets = [(b"bad", HOST, LAN)]
    monitor = site.RegisteredGatewayMonitor(cfg, track_interfaces=fault != "disabled",
                                            first_window=(stamp, (LAN,), packets))
    if fault:
        with pytest.raises(ValueError):
            monitor._scan_sample()
    else:
        monitor.latest = monitor._scan_sample()
        assert monitor.latest[0] == stamp
        assert monitor.latest[1].identity == IDENTITY
        monitor.first_scan.set()
        seen = []
        monkeypatch.setattr(site, "verify_gateway_address", lambda g, _: seen.append(g.identity) is None)
        assert monitor.reader().host == HOST
        assert seen == [IDENTITY]
        monkeypatch.setattr(site, "discover_gateways", lambda **kw: (_ for _ in ()).throw(OSError()))
        with pytest.raises(OSError):
            monitor._scan_sample()
    assert monitor.first_window is None
