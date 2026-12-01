import hashlib
import json
import sys
import time
from pathlib import Path

import pytest

from ldm.home_profile import build_home_profile

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows enrollment uses no-replace rename")


@pytest.fixture
def field(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import enroll_office_lamp as tool

    root = tmp_path / "site"
    (root / "state").mkdir(parents=True)
    data = tmp_path / "install"
    folder = data / "read-profile"
    folder.mkdir(parents=True)
    # ACL enforcement is separately exercised by test_office_lamp_credentials.
    monkeypatch.setattr(tool, "require_private_paths", lambda paths: [p.stat() for p in paths])
    target = {"gateway_identity": "synthetic", "room_id": 5, "node_id": 101, "product_type": 3}
    common = {"expires_at": time.time() + 900, "actor": "operator", "thread": "demo"}
    (data / "status.json").write_text(
        json.dumps({**common, **target, "status_key_file": str(folder / "status.key")})
    )
    for key in ("status", "web", "model", "owner"):
        (folder / (key + ".key")).write_bytes(key[0].encode() * 40)
    (folder / "field.zip").write_bytes(b"synthetic")
    profile = folder / "test.json"
    profile.write_text(
        json.dumps(
            {
                **common,
                "schema_version": 1,
                "target": target,
                "status_key_file": "status.key",
                "control": {
                    "web_key_file": "web.key",
                    "model_key_file": "model.key",
                    "owner_token_file": "owner.key",
                    "lamp_module_zip": "field.zip",
                    "lamp_module_sha256": hashlib.sha256(b"synthetic").hexdigest(),
                    "grant": "cycle",
                    "grant_mode": "repeatable",
                },
            }
        )
    )
    powers = [False, False]
    times = iter(range(45))

    def capture(status, case):
        nodes = [
            {"id": 101 + i, "pt": 3, "o": True, "params": {"p": p, "l": 40, "ct": 3500}}
            for i, p in enumerate(powers)
        ]
        return build_home_profile({"nodes": nodes}, case, f"2026-12-01T04:00:{next(times):02d}Z")

    monkeypatch.setattr(tool, "sample", capture)

    def step(phase, case=None, witness=None):
        return tool.commission(root, data, profile, phase, case, witness)

    return step, root / "policy.private.json", powers, profile


def test_requires_real_transitions_and_witness_before_publishing(field):
    step, policy, powers, _ = field
    case = step("begin")["case"]
    with pytest.raises(OSError):
        step("confirm", case, "app")
    for bad in ([False, False], [False, True], [True, True]):
        powers[:] = bad
        with pytest.raises(ValueError):
            step("toggled", case)
    assert not policy.exists()
    powers[:] = [True, False]
    step("toggled", case)
    with pytest.raises(ValueError):
        step("restored", case)
    powers[:] = [False, False]
    step("restored", case)
    with pytest.raises(ValueError):
        step("confirm", case)
    assert not policy.exists()
    assert step("confirm", case, "app") == step("confirm", case, "app")
    result = json.loads(policy.read_bytes())
    assert result["node_id"] == 101 and result["manual_recovery_verified"]
    assert result["owner_token_sha256"] == hashlib.sha256(b"o" * 40).hexdigest()
    policy.write_text('{"preexisting": true}')
    with pytest.raises(ValueError, match="preserved"):
        step("confirm", case, "app")
    assert json.loads(policy.read_bytes()) == {"preexisting": True}


def test_stale_or_changed_binding_cannot_continue(field):
    step, policy, _, profile = field
    case = step("begin")["case"]
    doc = json.loads(profile.read_bytes())
    doc["target"]["room_id"] += 1
    profile.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="active read enrollment"):
        step("toggled", case)
    doc["target"]["room_id"] -= 1
    doc["control"]["grant"] = "replacement"
    profile.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="changed"):
        step("toggled", case)
    doc["expires_at"] = 1
    profile.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="valid repeatable"):
        step("begin")
    assert not policy.exists()
