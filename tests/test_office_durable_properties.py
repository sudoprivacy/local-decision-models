"""Repeatable room properties remain bound to commissioned devices and their real value types."""
import hashlib
import json

import pytest

from enable_office_properties import commissioned_properties
from site_property_turn import permitted_value, property_policy, property_policy_path, validate_property_policy


def test_property_grant_scope_and_revocation(tmp_path, monkeypatch):
    monkeypatch.setenv("PROGRAMDATA", str(tmp_path))
    lamp = dict(room_id=7, node_id=41, product_type=3, label="灯1", name="阅读灯",
                property="brightness_percent", baseline=71)
    panel = dict(room_id=7, node_id=42, product_type=13, label="面板1", name="面板1",
                 property="backlight_on", baseline=False, node_channels=[1])
    contact = {**panel, "manual_control": "wall"}
    rows = commissioned_properties([lamp, panel, {**lamp, "node_id": 43}], [lamp], [contact])
    assert len(rows) == 2 and all("baseline" not in r for r in rows)
    assert permitted_value(rows[0], 1) and permitted_value(rows[0], 100)
    assert not permitted_value(rows[0], True) and not permitted_value(rows[0], 101)
    assert permitted_value(rows[1], False) and not permitted_value(rows[1], 0)
    parent = "b" * 64
    proof = tmp_path / "approved"
    proof.write_text(parent)
    cfg = dict(actor="employee", thread="room", expires_at=None, approval_file=str(proof),
               grant_lifetime="until_revoked", property_registration=parent, approval_digest=parent)
    policy = dict(actor="employee", thread="room", expires_at=None, gateway_identity="test",
                  properties=rows, parent_approval_sha256=parent)
    for key, field in (("web_key", "web_key"), ("web_score_key", "property_web_score_key")):
        keyfile = tmp_path / field
        keyfile.write_bytes(field.encode() * 7)
        cfg[field + "_file"] = str(keyfile)
        policy[key + "_sha256"] = hashlib.sha256(keyfile.read_bytes()).hexdigest()
    path = property_policy_path(cfg)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(policy))
    cfg["property_policy_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert property_policy(cfg) == policy
    with pytest.raises(PermissionError):
        validate_property_policy({**cfg, "actor": "different"}, policy)
    with pytest.raises(PermissionError):
        validate_property_policy({k: v for k, v in cfg.items() if k != "property_registration"}, policy)
    proof.unlink()
    with pytest.raises(PermissionError):
        property_policy(cfg)
