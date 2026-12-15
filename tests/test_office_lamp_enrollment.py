import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from ldm.home_profile import build_home_profile

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows enrollment uses no-replace rename")


def test_windows_powershell_reads_each_named_policy_directory(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import enroll_office_lamp as tool

    monkeypatch.setenv("PROGRAMDATA", str(tmp_path))
    root = tmp_path / "LocalDecisionModels" / "single-lamp"
    folder = root / "targets" / ("a" * 64)
    folder.mkdir(parents=True)
    policy = folder / "policy.private.json"
    policy.write_text("{}")
    run = subprocess.run

    def check_directories(args, **kwargs):
        assert json.loads(kwargs["env"]["LDM_SIGNED_LAMP_DIRECTORIES"]) == [
            str(root), str(folder.parent), str(folder),
        ]
        # Exercise the deployed Windows PowerShell parser and actual metadata reads
        # without publishing a policy or granting any rights in the test directory.
        preflight, boundary, _ = args[-1].partition("$file = [IO.File]::GetAccessControl")
        assert boundary
        return run([*args[:-1], preflight + "\nif ($parents.Count -ne 3) { exit 3 }"], **kwargs)

    monkeypatch.setattr(tool, "require_private_paths", lambda paths: [p.stat() for p in paths])
    monkeypatch.setattr(tool.subprocess, "run", check_directories)
    tool.grant_runtime_read(policy)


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
    import site_field_process as releases
    monkeypatch.setattr(releases, "SINGLE_LAMP_RELEASE", doc["control"]["lamp_module_sha256"])
    multi = b"synthetic reviewed multi-target release"
    multi_digest = hashlib.sha256(multi).hexdigest()
    monkeypatch.setattr(releases, "NAMED_LAMP_RELEASE", multi_digest)
    named = profile.parent / f"commissioned-lamps-{multi_digest[:12]}.zip"
    named.write_bytes(b"wrong artifact")
    with pytest.raises(ValueError, match="multi-lamp field executor"):
        office_site.validated_configs(profile)
    named.write_bytes(multi)
    assert office_site.validated_configs(profile)["turn"]["lamp_cli"][-2:] == [str(named), multi_digest]
    assert probe.call_args.args[0][-5:] == [str(named), multi_digest, "--target", handle, "status"]
    probe.return_value = subprocess.CompletedProcess([], 2, b"", b"unsupported argument")
    with pytest.raises(ValueError, match="field module"):
        office_site.validated_configs(profile)
    probe.return_value = subprocess.CompletedProcess([], 1, b'{"error_code":"unsupported_selector"}')
    with pytest.raises(ValueError, match="field module"):
        office_site.validated_configs(profile)

@pytest.mark.parametrize("durable", [False, True])
def test_activates_commissioned_lamps_and_preserves_old_room_on_failure(field, tmp_path, monkeypatch, durable):
    import subprocess

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "packaging/office-windows"))
    import activate_office_named_lamps as activation
    import office_site as site
    import provision_office_lamp_credentials as credentials

    _, _, _, current = field
    data = current.parent.parent
    monkeypatch.setattr(site, "DATA", data)
    monkeypatch.setenv("PROGRAMDATA", str(tmp_path))
    def check_paths(paths):
        for path in paths:
            path.stat()

    monkeypatch.setattr(credentials, "require_private_paths", check_paths)
    monkeypatch.setattr(activation, "require_private_paths", check_paths)
    document = json.loads(current.read_bytes())
    document["read_nodes"] = [dict(node_id=i, room_id=5, product_type=3, label=f"灯{i}") for i in range(101, 105)]
    document["control"]["web_score_key_file"] = "score.key"
    score = current.parent / "score.key"
    score.write_bytes(b"signed" * 10)
    old_window = dict(document, expires_at=time.time() - 600)
    (current.parent / "yesterday.json").write_text(json.dumps(old_window))
    current.write_text(json.dumps(document))
    policy = dict(gateway_identity="synthetic", room_id=5, physical_target_confirmed=True, manual_recovery_verified=True,
                  owner_token_sha256=hashlib.sha256(b"o" * 40).hexdigest())
    root = tmp_path / "LocalDecisionModels/single-lamp"
    root.mkdir(parents=True)
    (root / "policy.private.json").write_text(json.dumps(dict(policy, node_id=101)))
    def grant(node):
        handle = hashlib.sha256(f'["synthetic",{node}]'.encode()).hexdigest()
        path = root / "targets" / handle / "policy.private.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(dict(policy, node_id=node)))
        return path

    grant(102)
    grant(104)
    def probe(cmd, **kwargs):
        assert cmd[-1] == "status"
        return subprocess.CompletedProcess(cmd, 0, b'{"status":"idle","write_attempts_upper_bound":0}')
    monkeypatch.setattr(site.subprocess, "run", probe)
    def start(path):
        for kind, config in site.validated_configs(path).items():
            (data / (kind + ".json")).write_text(json.dumps(config))
        (data / "enrolled.json").write_text(json.dumps({"profile": str(path)}))
    stops = []
    monkeypatch.setattr(site, "start", start)
    monkeypatch.setattr(site, "stop", lambda kinds: stops.append(tuple(kinds)))
    start(current)
    binding = tmp_path / "employee.json"
    if durable:
        site.manage_lamp_approval("authorize-lamp-until-revoked")
        current = Path(json.loads((data / "enrolled.json").read_bytes())["profile"])
        document = json.loads(current.read_bytes())
        stops.clear()
    original = dict(actor="operator", thread="demo", room_advice=True, room_lamp_control=True,
                    host="127.0.0.1", port=18770, service_key="w"*40, web_score_key_file=str(score))
    binding.write_text(json.dumps(dict(original, thread="different")))
    with pytest.raises(ValueError, match="employee room"):
        activation.activate(binding)
    assert not stops
    binding.write_text(json.dumps(original))
    with monkeypatch.context() as scoped:
        def fail_store(path, doc):
            raise OSError("synthetic publication failure")
        scoped.setattr(site, "store", fail_store)
        with pytest.raises(OSError, match="publication failure"):
            activation.activate(binding)
    assert json.loads((data / "enrolled.json").read_bytes())["profile"] == str(current)
    assert json.loads(binding.read_bytes()) == original
    assert activation.activate(binding) == {"active_named_lamps": 2, "pending": 1, "device_commands_sent": 0}
    installed = Path(json.loads((data / "enrolled.json").read_bytes())["profile"])
    expected = {**document, "control": {**document["control"], "additional_lamps": ["灯102", "灯104"]}}
    if durable:
        expected["control"]["approval_parent_sha256"] = hashlib.sha256(current.read_bytes()).hexdigest()
        assert site.validated_configs(installed)["turn"]["approval_digest"] == expected["control"]["approval_parent_sha256"]
    assert json.loads(installed.read_bytes()) == expected
    assert json.loads(binding.read_bytes()) == dict(original, room_named_lamp_control=True)
    before = len(stops)
    assert activation.activate(binding)["active_named_lamps"] == 2 and len(stops) == before
    grant(103)
    assert activation.activate(binding) == {"active_named_lamps": 3, "pending": 0, "device_commands_sent": 0}
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "plugins/office-lamp"))
    with pytest.raises(ValueError, match="Enable signed native group"):
        activation.set_direct_power(binding, True)
    status = json.loads((data / "status.json").read_bytes())
    active = dict(json.loads(binding.read_bytes()), room_batch_control=True,
                  status={"host":"127.0.0.1", "port":status["port"], "service_key":"s"*40})
    binding.write_text(json.dumps(active))
    before = len(stops)
    assert activation.set_direct_power(binding, True) == {"direct_lamps": 4, "device_commands_sent": 0}
    updated = json.loads(binding.read_bytes())
    standing = updated.pop("direct_group_power")
    assert updated == active
    assert standing["actor"] == "operator" and standing["thread"] == "demo"
    assert set(standing["lamps"]) == {"灯101","灯102","灯103","灯104"}
    assert standing["lamps"]["灯101"].startswith("primary:")
    assert standing["lamps"]["灯102"] == status["additional_lamps"]["102"]
    assert activation.set_direct_power(binding, False) == {"direct_lamps": 0, "device_commands_sent": 0}
    assert json.loads(binding.read_bytes()) == active and len(stops) == before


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
