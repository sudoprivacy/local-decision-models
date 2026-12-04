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
    # These state-machine fixtures use a normal user's temporary directory.
    monkeypatch.setattr(tool, "grant_runtime_read", lambda path: path.stat())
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

    def step(phase, case=None, witness=None, label=None):
        return tool.commission(root, data, profile, phase, case, witness, label)

    return step, root / "policy.private.json", powers, profile


def test_additional_lamp_gets_its_own_policy_and_observations(field):
    step, primary, powers, profile = field
    status_path = profile.parent.parent / "status.json"
    status = json.loads(status_path.read_bytes())
    status["read_nodes"] = [
        dict(node_id=101, room_id=5, product_type=3, label="主灯"),
        dict(node_id=102, room_id=5, product_type=3, label="灯乙"),
    ]
    status_path.write_text(json.dumps(status))
    doc = json.loads(profile.read_bytes())
    for labels in (["主灯", "灯乙"], ["灯乙", "灯乙"], ["未登记", "灯乙"]):
        doc["control"]["additional_lamps"] = labels
        profile.write_text(json.dumps(doc))
        with pytest.raises(ValueError):
            step("begin", label="灯乙")
    doc["control"]["additional_lamps"] = ["灯乙"]
    profile.write_text(json.dumps(doc))
    case = step("begin", label="灯乙")["case"]
    with pytest.raises(OSError):
        step("toggled", case)
    powers[:] = [True, False]
    with pytest.raises(ValueError):
        step("toggled", case, label="灯乙")
    powers[:] = [False, True]
    step("toggled", case, label="灯乙")
    powers[:] = [False, False]
    step("restored", case, label="灯乙")
    step("confirm", case, "wall", label="灯乙")
    handle = hashlib.sha256(b'["synthetic",102]').hexdigest()
    policy = primary.parent / "targets" / handle / primary.name
    assert json.loads(policy.read_bytes()) == dict(
        node_id=102, room_id=5, gateway_identity="synthetic", physical_target_confirmed=True,
        manual_recovery_verified=True, owner_token_sha256=hashlib.sha256(b"o" * 40).hexdigest(),
    )
    assert not primary.exists()


def test_observer_publishes_saved_samples_before_operator_continues(field, monkeypatch):
    import enroll_office_lamp as tool

    step, policy, powers, _ = field
    events = []
    monkeypatch.setattr(tool.time, "sleep", lambda _: None)

    def operator(receipt):
        events.append((receipt.get("captured"), receipt.get("waiting_for")))
        case_dir = policy.parent / ("commission-" + receipt["case"])
        if "captured" in receipt:
            assert (case_dir / (receipt["captured"] + ".json")).is_file()
        if receipt.get("waiting_for") == "toggled":
            powers[0] = True
        elif receipt.get("waiting_for") == "restored":
            assert (case_dir / "toggled.json").is_file()
            powers[0] = False

    result = tool.observe_cycle(step, None, 20, operator)
    assert events == [("begin", None), (None, "toggled"), ("toggled", None), (None, "restored"), ("restored", None)]
    assert result["observations_complete"] and result["device_commands_sent"] == 0
    assert not policy.exists()


def test_observer_resumes_same_case_after_timeout_without_losing_samples(field, monkeypatch):
    import enroll_office_lamp as tool

    step, policy, powers, _ = field
    case = step("begin")["case"]
    saved = policy.parent / ("commission-" + case)
    first = (saved / "begin.json").read_bytes()
    clock = [0]
    monkeypatch.setattr(tool.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(tool.time, "sleep", lambda sec: clock.__setitem__(0, clock[0] + sec))
    with pytest.raises(TimeoutError, match=case):
        tool.observe_cycle(step, case, 2, lambda receipt: None)
    assert not (saved / "toggled.json").exists() and not policy.exists()
    powers[0] = True

    def restore(receipt):
        if receipt.get("captured") == "toggled":
            powers[0] = False

    result = tool.observe_cycle(step, case, 2, restore)
    assert result["case"] == case and result["observations_complete"]
    assert (saved / "begin.json").read_bytes() == first
    assert not policy.exists()


def test_observer_resumes_after_captured_toggle_without_a_second_switch(field, monkeypatch):
    import enroll_office_lamp as tool

    step, policy, powers, _ = field
    case = step("begin")["case"]
    powers[0] = True
    step("toggled", case)
    stored = policy.parent / ("commission-" + case) / "toggled.json"
    toggled = stored.read_bytes()
    waiting = []
    monkeypatch.setattr(tool.time, "sleep", lambda _: None)

    def operator(receipt):
        if "waiting_for" in receipt:
            waiting.append(receipt["waiting_for"])
            assert receipt["waiting_for"] == "restored"
            powers[0] = False

    assert tool.observe_cycle(step, case, 10, operator)["observations_complete"]
    assert waiting == ["restored"] and stored.read_bytes() == toggled
    assert not policy.exists()


def test_observer_stops_on_sibling_change_and_retains_previous_receipt(field, monkeypatch):
    import enroll_office_lamp as tool

    step, policy, powers, _ = field
    case = step("begin")["case"]
    powers[1] = True
    monkeypatch.setattr(tool.time, "sleep", lambda _: pytest.fail("unexpected changes must not be polled"))
    with pytest.raises(ValueError, match="outside the requested"):
        tool.observe_cycle(step, case, 10, lambda _: None)
    assert not (policy.parent / ("commission-" + case) / "toggled.json").exists()
    assert not policy.exists()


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


def test_read_access_is_published_only_for_a_witnessed_matching_policy(field, monkeypatch):
    import enroll_office_lamp as tool

    step, policy, powers, _ = field
    changes = []

    def deny_access(path):
        changes.append(path)
        raise PermissionError("runtime read access unavailable")

    monkeypatch.setattr(tool, "grant_runtime_read", deny_access)
    case = step("begin")["case"]
    powers[0] = True
    step("toggled", case)
    powers[0] = False
    step("restored", case)
    with pytest.raises(ValueError, match="independent confirmation"):
        step("confirm", case)
    assert changes == []
    with pytest.raises(PermissionError, match="read access"):
        step("confirm", case, "wall")
    assert not policy.exists() and len(changes) == 1 and not changes[0].exists()

    changes.clear()
    monkeypatch.setattr(tool, "grant_runtime_read", changes.append)
    assert step("confirm", case, "wall")["policy_verified"]
    assert policy.exists() and policy not in changes  # permissions applied before the atomic rename
    old = policy.read_bytes()
    assert step("confirm", case, "wall")["policy_verified"]
    assert changes[-1] == policy and policy.read_bytes() == old
    changes.clear()
    policy.write_text('{"different": true}')
    with pytest.raises(ValueError, match="preserved"):
        step("confirm", case, "wall")
    assert policy not in changes and json.loads(policy.read_bytes()) == {"different": True}


def test_installer_registers_only_the_targets_accepted_by_the_field_cli(field, tmp_path, monkeypatch):
    import subprocess
    from unittest.mock import Mock

    _, _, _, profile = field
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "packaging/office-windows"))
    import office_site
    import provision_office_lamp_credentials as credentials

    monkeypatch.setenv("PROGRAMDATA", str(tmp_path))
    monkeypatch.setattr(credentials, "require_private_paths", lambda paths: [p.stat() for p in paths])
    doc = json.loads(profile.read_bytes())
    target = doc["target"]
    doc["read_nodes"] = [dict(node_id=102, room_id=5, product_type=3, label="灯乙")]
    doc["control"].update(additional_lamps=["灯乙"], web_score_key_file="score.key")
    (profile.parent / "score.key").write_bytes(b"signed" * 10)
    profile.write_text(json.dumps(doc))
    folder = tmp_path / "LocalDecisionModels/single-lamp"
    folder.mkdir(parents=True)
    base_policy = dict(gateway_identity=target["gateway_identity"], room_id=5, node_id=101,
                       physical_target_confirmed=True, manual_recovery_verified=True,
                       owner_token_sha256=hashlib.sha256(b"o" * 40).hexdigest())
    (folder / "policy.private.json").write_text(json.dumps(base_policy))
    handle = hashlib.sha256(b'["synthetic",102]').hexdigest()
    extra = folder / "targets" / handle / "policy.private.json"
    extra.parent.mkdir(parents=True)
    probe = Mock(return_value=subprocess.CompletedProcess([], 0, b'{"status":"idle","write_attempts_upper_bound":0}'))
    monkeypatch.setattr(office_site.subprocess, "run", probe)
    for actual in (None, dict(base_policy, node_id=102, manual_recovery_verified=1), base_policy):
        if actual:
            extra.write_text(json.dumps(actual))
        with pytest.raises((FileNotFoundError, ValueError)):
            office_site.validated_configs(profile)
        probe.assert_not_called()
    extra.write_text(json.dumps(dict(base_policy, node_id=102)))
    result = office_site.validated_configs(profile)
    assert result["status"]["additional_lamps"] == {"102": handle}
    assert result["turn"]["additional_lamps"] == {handle: dict(target, node_id=102)}
    assert probe.call_args.args[0][-3:] == ["--target", handle, "status"]
    assert probe.call_args.kwargs["input"] == b"o" * 40 + b"\n"
    probe.return_value = subprocess.CompletedProcess([], 1, b'{"error_code":"unsupported_selector"}')
    with pytest.raises(ValueError, match="field module"):
        office_site.validated_configs(profile)

@pytest.mark.parametrize("scope", ["single", "additional_lamps", "curtain_control", "channel_control"])
def test_until_revoked_only_reuses_the_commissioned_lamp(field, tmp_path, monkeypatch, scope):
    from ldm.site_approval import approval_active
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "packaging/office-windows"))
    import office_site as site
    import provision_office_lamp_credentials as creds
    _, _, _, profile = field
    data = profile.parent.parent
    monkeypatch.setattr(site, "DATA", data)
    monkeypatch.setattr(creds, "require_private_paths", lambda paths: [p.stat() for p in paths])
    monkeypatch.setenv("PROGRAMDATA", str(tmp_path))
    doc = json.loads(profile.read_bytes())
    doc["control"]["web_score_key_file"] = "score.key"
    (profile.parent / "score.key").write_bytes(b"q" * 40)
    policy = tmp_path / "LocalDecisionModels/single-lamp/policy.private.json"
    policy.parent.mkdir(parents=True)
    policy.write_text(json.dumps({**{k:doc["target"][k] for k in ("gateway_identity","room_id","node_id")},
                                 "physical_target_confirmed":True, "manual_recovery_verified":True,
                                 "owner_token_sha256":hashlib.sha256((profile.parent/"owner.key").read_bytes()).hexdigest()}))
    profile.write_text(json.dumps(doc))
    original = site.validated_configs(profile)
    for name, config in original.items():
        (data / (name + ".json")).write_text(json.dumps(config))
    (data / "enrolled.json").write_text(json.dumps({"profile":str(profile)}))
    stopped = []
    def start(candidate):
        installed = site.validated_configs(candidate)
        (data / "enrolled.json").write_text(json.dumps({"profile":str(candidate)}))
        return installed
    monkeypatch.setattr(site, "start", start)
    monkeypatch.setattr(site, "stop", lambda ports: stopped.append(tuple(ports)))
    if scope != "single":
        (doc["control"] if scope == "additional_lamps" else doc)[scope] = {}
        profile.write_text(json.dumps(doc))
        with pytest.raises(ValueError):
            site.manage_lamp_approval("authorize-lamp-until-revoked")
        assert not stopped
        return
    proof = site.manage_lamp_approval("authorize-lamp-until-revoked")
    assert all(approval_active(config) for config in proof.values())
    assert proof["turn"]["target"] == original["turn"]["target"]
    assert proof["turn"]["grant"] == original["turn"]["grant"]
    assert site.manage_lamp_approval("authorize-lamp-until-revoked") == proof
    assert len(stopped) == 1
    assert site.manage_lamp_approval("revoke-lamp")["device_commands_sent"] == 0
    assert all(not approval_active(config) for config in proof.values())
    with pytest.raises(ValueError):
        site.manage_lamp_approval("authorize-lamp-until-revoked")
