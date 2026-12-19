import json
import sys
import time
from datetime import UTC, datetime
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_office_room_read as diagnostic
import site_lamp_status


@pytest.fixture
def registered():
    row = {"label": "synthetic", "room_id": 1, "product_type": 3, "node_id": 2}
    target = {k: v for k, v in row.items() if k != "label"}
    target["gateway_identity"] = "fixture"
    key = "fixture-test-" * 4
    base = {"actor": "fixture-user", "thread": "fixture-thread", "expires_at": time.time() + 1000, "read_nodes": [row]}
    return ({**base, "target": target}, {**base, **target, "port": 18774}, {
        "actor": base["actor"], "thread": base["thread"],
        "status": {"host": "127.0.0.1", "port": 18774, "service_key": key},
    }, key.encode())


@pytest.mark.parametrize("problem,failed", [
    ("healthy", set()), ("actor", {"actor_matches"}), ("thread", {"thread_matches"}),
    ("expired", {"approval_active_on_disk"}), ("no_scope", {"room_has_read_targets"}),
    ("wrong_key", {"read_credential_matches"}), ("moved", {"profile_matches_saved_status_config"}),
    ("wrong_port", {"read_endpoint_matches"}), ("external", {"read_endpoint_matches"}),
])
def test_saved_config_checks(registered, problem, failed):
    profile, status, employee, key = registered
    if problem in ("actor", "thread"):
        employee[problem] = "unmatched"
    elif problem == "expired":
        profile["expires_at"] = status["expires_at"] = 1
    elif problem == "no_scope":
        profile["read_nodes"] = status["read_nodes"] = []
    elif problem == "wrong_key":
        key = b"different" * 5
    elif problem == "moved":
        profile["target"]["node_id"] = 3
    elif problem == "wrong_port":
        employee["status"]["port"] = 18770
    elif problem == "external":
        employee["status"]["host"] = "outside.invalid"
    result = diagnostic.check_registration(profile, status, employee, key)
    assert {k for k, valid in result.items() if not valid} == failed
    assert all(type(value) is bool for value in result.values())


def test_durable_registration_uses_installed_approval(registered, tmp_path):
    profile, status, employee, key = registered
    proof = tmp_path / "fixture.approved"
    digest = "a" * 64
    for doc in (status, profile):
        doc.update(grant_lifetime="until_revoked", expires_at=None)
    status.update(approval_file=str(proof), approval_digest=digest)
    proof.write_bytes(digest.encode())
    assert diagnostic.check_registration(profile, status, employee, key)["approval_active_on_disk"]
    proof.rename(proof.with_suffix(".revoked"))
    assert not diagnostic.check_registration(profile, status, employee, key)["approval_active_on_disk"]


@pytest.mark.parametrize("result_type,code,ok", [
    ("healthy", 200, True), ("loaded_stale_key", 403, False), ("missing_target", 200, False),
    ("stale_sample", 200, False),
])
def test_live_read_checks_the_loaded_status_server(registered, monkeypatch, result_type, code, ok):
    _, status, employee, key = registered
    reads = []
    def observe(config, **opts):
        reads.append(opts)
        stamp = datetime.now(UTC) if result_type != "stale_sample" else datetime(2025, 1, 1, tzinfo=UTC)
        rows = [] if result_type == "missing_target" else [{"label": "synthetic", "product_type": 3}]
        return {"devices": rows, "observed_at": stamp.isoformat(timespec="milliseconds")}
    monkeypatch.setattr(site_lamp_status, "observe_devices", observe)
    with ThreadingHTTPServer(("127.0.0.1", 0), site_lamp_status.Handler) as server:
        status["port"] = server.server_port
        server.config = status
        server.auth = b"Bearer " + (key if result_type != "loaded_stale_key" else b"old")
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            result = diagnostic.probe(employee, status)
        finally:
            server.shutdown()
            worker.join()
    assert result["read_http"] == code and result["fresh_registered_room"] is ok
    assert reads == ([] if code == 403 else [{"for_model": True, "include_backlight": False, "reader": None}])
    assert "fixture" not in json.dumps(result)


def test_scene_resolves_after_authenticated_fresh_room_read(registered, monkeypatch):
    _, status, employee, key = registered
    employee.update(room_named_lamp_control=True, room_lamp_control=True, room_batch_control=True)
    scene = {"id": "test", "name": "test", "steps": [{"targets": "room_lamps", "goal": False}]}

    def observe(config, **options):
        assert options == {"for_model": True, "include_backlight": True, "reader": None}
        row = dict(label="synthetic", product_type=3, online=True, demo_lamp=True, display_name="test", state={"power": True})
        return {"devices": [row], "observed_at": datetime.now(UTC).isoformat(),
                "lamp_bindings": {"test": {"bound": True}}, "absolute_lamp_power": True}

    monkeypatch.setattr(site_lamp_status, "observe_devices", observe)
    with ThreadingHTTPServer(("127.0.0.1", 0), site_lamp_status.Handler) as server:
        status["port"] = server.server_port
        server.config, server.auth = status, b"Bearer " + key
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            report = diagnostic.probe(employee, status, scene)
        finally:
            server.shutdown()
            worker.join()
    assert report["read_http"] == 200 and report["fresh_registered_room"]
    assert report["scene_members"] == {"power": {"targets": 1, "needs_change": 1}}
    assert len(report["scene_revision"]) == 64
