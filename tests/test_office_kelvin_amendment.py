import copy
import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for folder in ("scripts", "plugins/office-lamp"):
    sys.path.insert(0, str(ROOT / folder))

import amend_office_kelvin as amend
from site_property_turn import property_policy, revision_path


def events():
    rows = [
        dict(event="matched", lights=2, field_kelvin=True, start_state_known=True),
        dict(event="read_target", name="Test Spot", baseline_ct=4000, baseline_brightness=100,
             power=False, matches=1, other_lamps=1),
        dict(event="independent_kelvin", name="Test Spot", goal=2700, other_lamps=1),
        dict(event="independent_kelvin", name="Test Spot", goal=4500, other_lamps=1),
        dict(event="independent_restored", name="Test Spot", baseline_ct=4000, power=False, restored=True),
    ]
    return [dict(r, utc=f"2026-01-01T00:00:0{i}Z") for i, r in enumerate(rows)]


def encode(rows):
    return b"\n".join(json.dumps(r).encode() for r in rows)


@pytest.mark.parametrize("index,field,value", [
    (0, "lights", 3), (0, "start_state_known", False), (1, "matches", 2), (1, "name", "Other"),
    (2, "other_lamps", 0), (2, "goal", True), (2, "goal", 6501), (3, "utc", "2026-01-01T00:00:00Z"),
    (3, "name", "Other"), (4, "restored", False), (4, "baseline_ct", 3900), (4, "power", True),
])
def test_reject_incomplete_or_unrelated_observations(index, field, value):
    rows = events()
    rows[index][field] = value
    with pytest.raises(ValueError):
        amend.witnessed_values(encode(rows), "Test Spot")


@pytest.fixture
def grant(tmp_path, monkeypatch):
    monkeypatch.setenv("PROGRAMDATA", str(tmp_path))
    root = tmp_path / "LocalDecisionModels" / "properties"
    root.mkdir(parents=True)
    config = dict(actor="employee", thread="example", expires_at=time.time() + 3600)
    scope = dict(config, gateway_identity="fixture-gateway")
    for name, setting in (("web_key", "web_key"), ("web_score_key", "property_web_score_key")):
        key = tmp_path / name
        key.write_bytes((name.encode() + b".") * 40)
        config[setting + "_file"] = str(key)
        scope[name + "_sha256"] = amend.digest(key.read_bytes())
    target = dict(node_id=2, room_id=1, product_type=3, name="Test Spot", label="Lamp 2",
                  property=amend.KELVIN, baseline=4000)
    old_row = dict(target, name="Test Strip", node_id=1, label="Lamp 1", values=[6500, 2700],
                   physical_target_confirmed=True, manual_control="app", baseline=6500)
    old = dict(scope, properties=[old_row])
    path = root / "policy.private.json"
    path.write_bytes(json.dumps(old).encode())
    return scope, config, target, old, path


def test_add_new_target_extend_existing_and_invalidate_when_base_changes(grant):
    scope, config, target, old, path = grant
    start, values = amend.witnessed_values(encode(events()), "Test Spot")
    field = dict(p=False, l=100, ct=4000)
    before = path.read_bytes()
    new = amend.proposal(old, config, scope, target, start, field, values)
    assert new["properties"][0] == old["properties"][0]
    assert new["properties"][1]["values"] == [2700, 4000, 4500]
    assert {k:v for k,v in new.items() if k != "properties"} == scope
    with pytest.raises(ValueError, match="already"):
        amend.proposal(new, config, scope, target, start, field, values)
    pre = copy.deepcopy(new)
    pre["properties"][1].update(values=[3800, 4000], manual_control="wall")
    updated = amend.proposal(pre, config, scope, target, start, field, values)
    assert updated["properties"][1]["values"] == [3800, 4000, 2700, 4500]
    assert updated["properties"][1]["manual_control"] == "wall"
    base_sha = amend.digest(before)
    record = json.dumps(dict(base_sha256=base_sha, policy=new)).encode()
    revision = amend.digest(record)
    rev_path = revision_path(path, revision)
    rev_path.write_bytes(record)
    cfg = dict(config, property_base_sha256=base_sha, property_policy_sha256=revision)
    assert property_policy(cfg) == new
    assert property_policy(dict(config, property_policy_sha256=base_sha)) == old
    path.write_bytes(before + b" ")
    with pytest.raises(PermissionError, match="original"):
        property_policy(cfg)
    path.write_bytes(before)
    rev_path.write_bytes(record + b" ")
    with pytest.raises(PermissionError, match="revision"):
        property_policy(cfg)
    with pytest.raises(ValueError):
        revision_path(path, "../elsewhere")


def test_different_scope_or_unrestored_state_cannot_be_amended(grant):
    scope, config, target, old, path = grant
    start, values = amend.witnessed_values(encode(events()), "Test Spot")
    field = dict(p=False, l=100, ct=4000)
    for change in ({"expires_at": scope["expires_at"] + 1}, {"actor": "other"},
                   {"gateway_identity": "other"}, {"web_key_sha256": "0"*64}):
        with pytest.raises(ValueError, match="profile differ"):
            amend.proposal(old, config, {**scope, **change}, target, start, field, values)
    for changed in ({"p": True}, {"l": 90}, {"ct": 4500}):
        with pytest.raises(ValueError, match="baseline"):
            amend.proposal(old, config, scope, target, start, {**field, **changed}, values)
    assert json.loads(path.read_bytes()) == old
