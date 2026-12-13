import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows site credential storage")
source = Path(__file__).resolve().parents[1] / "scripts/provision_office_lamp_credentials.py"
spec = importlib.util.spec_from_file_location("provision_office_lamp_credentials", source)
credentials = importlib.util.module_from_spec(spec)
spec.loader.exec_module(credentials)


@pytest.fixture
def site(tmp_path):
    data = tmp_path / "OfficeGateway"
    data.mkdir()
    sid = subprocess.check_output(["whoami", "/user", "/fo", "csv", "/nh"]).decode("mbcs").split('"')[-2]
    subprocess.run(["icacls", data, "/inheritance:r", "/grant:r", f"*{sid}:(OI)(CI)F"], check=True)
    folder = data / "read-profile"
    folder.mkdir()
    target = {"gateway_identity": "synthetic", "room_id": 1, "node_id": 2, "product_type": 3}
    common = {"actor": "synthetic", "thread": "test", "expires_at": int(time.time()) + 300}
    (folder / "status.key").write_bytes(b"s" * 40)
    (data / "status.json").write_text(
        json.dumps({**common, **target, "status_key_file": str(folder / "status.key")})
    )
    profile = folder / "pending.json"
    control = {"web_key_file": "write.key", "model_key_file": "model.key", "owner_token_file": "owner.key"}
    profile.write_text(
        json.dumps(
            {
                **common,
                "schema_version": 1,
                "target": target,
                "status_key_file": "status.key",
                "control": control,
            }
        )
    )
    delivery = {
        "profile_sha256": hashlib.sha256(profile.read_bytes()).hexdigest(),
        "web_key": "w" * 40,
        "model_key": "m" * 40,
    }
    return data, profile, delivery


def test_idempotent_delivery_preserves_owner_and_conflicting_keys(site):
    data, profile, delivery = site
    assert credentials.provision(*site)["created"] == 3
    owner = profile.with_name("owner.key").read_bytes()
    assert credentials.provision(*site)["created"] == 0
    with pytest.raises(ValueError, match="nothing replaced"):
        credentials.provision(data, profile, {**delivery, "web_key": "x" * 40})
    assert profile.with_name("write.key").read_bytes() == delivery["web_key"].encode()
    assert profile.with_name("owner.key").read_bytes() == owner


def test_web_scoring_key_is_separate_and_bound_to_profile_revision(site):
    data, profile, delivery = site
    doc = json.loads(profile.read_bytes())
    doc["control"]["web_score_key_file"] = "score.key"
    profile.write_text(json.dumps(doc))
    delivery.update(profile_sha256=hashlib.sha256(profile.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="differs from this profile"):
        credentials.provision(data, profile, delivery)
    with pytest.raises(ValueError, match="distinct"):
        credentials.provision(data, profile, {**delivery, "web_score_key": delivery["web_key"]})
    delivery["web_score_key"] = "q" * 40
    assert credentials.provision(data, profile, delivery)["created"] == 4
    assert credentials.provision(data, profile, delivery)["created"] == 0
    assert profile.with_name("score.key").read_bytes() == b"q" * 40


@pytest.mark.parametrize("problem", ["different enrollment", "wider ACL", "same credentials"])
def test_reject_before_creating_keys(site, problem):
    data, profile, delivery = site
    if problem == "different enrollment":
        state = json.loads((data / "status.json").read_bytes())
        (data / "status.json").write_text(json.dumps({**state, "node_id": 7}))
    elif problem == "wider ACL":
        subprocess.run(["icacls", profile.parent, "/grant", "*S-1-5-32-545:(OI)(CI)R"], check=True)
    else:
        delivery["web_key"] = delivery["model_key"]
    with pytest.raises(ValueError):
        credentials.provision(data, profile, delivery)
    assert not any(profile.with_name(name).exists() for name in ("write.key", "model.key", "owner.key"))


def test_add_curtain_and_contact_scoring_to_an_existing_lamp_site(site, monkeypatch):
    data, profile, delivery = site
    credentials.provision(*site)
    owner = profile.with_name("owner.key").read_bytes()
    doc = json.loads(profile.read_bytes())
    doc["curtain_control"] = {**doc["control"], "web_score_key_file": "curtain-score.key"}
    doc["channel_control"] = {"web_key_file": "write.key", "web_score_key_file": "contact-score.key"}
    doc["control"]["web_score_key_file"] = "lamp-score.key"
    profile.write_text(json.dumps(doc))
    delivery.update(profile_sha256=hashlib.sha256(profile.read_bytes()).hexdigest(),
                    web_score_key="l" * 40, curtain_web_score_key="c" * 40)
    with pytest.raises(ValueError, match="differs from this profile"):
        credentials.provision(data, profile, delivery)
    with pytest.raises(ValueError, match="distinct"):
        credentials.provision(data, profile, {**delivery, "channel_web_score_key": delivery["curtain_web_score_key"]})
    assert not profile.with_name("curtain-score.key").exists()
    delivery["channel_web_score_key"] = "t" * 40
    assert credentials.provision(data, profile, delivery)["created"] == 3
    assert credentials.provision(data, profile, delivery)["created"] == 0
    assert profile.with_name("curtain-score.key").read_bytes() == b"c" * 40
    assert profile.with_name("contact-score.key").read_bytes() == b"t" * 40
    assert profile.with_name("owner.key").read_bytes() == owner
    assert not (data / "turn.json").exists()

    # The installed runtime must also load its lamp scorer with the two extra credentials present.
    root = source.parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    monkeypatch.syspath_prepend(str(root / "packaging/office-windows"))
    monkeypatch.setenv("PROGRAMDATA", str(data))
    import office_site

    archive = profile.with_name("synthetic.zip")
    archive.write_bytes(b"fixture")
    doc["control"].update(grant="demo", lamp_module_zip=archive.name,
                          lamp_module_sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
    policy = data / "LocalDecisionModels/single-lamp/policy.private.json"
    policy.parent.mkdir(parents=True)
    policy.write_text(json.dumps({**doc["target"], "physical_target_confirmed": True,
                                  "manual_recovery_verified": True, "owner_token_sha256": hashlib.sha256(owner).hexdigest()}))
    turn = office_site.lamp_configs(profile, doc)["turn"]
    assert Path(turn["web_score_key_file"]) == profile.with_name("lamp-score.key")


@pytest.mark.parametrize("site_scored_curtain", [False, True])
def test_employee_room_activates_reviewed_families_together_and_rolls_back(site, monkeypatch, site_scored_curtain):
    data, current, delivery = site
    root = source.parents[1]
    monkeypatch.syspath_prepend(str(root / "plugins/office-lamp"))
    monkeypatch.syspath_prepend(str(root / "scripts"))
    monkeypatch.syspath_prepend(str(root / "packaging/office-windows"))
    import activate_office_actuators as actuator
    import office_site as runtime

    monkeypatch.setenv("PROGRAMDATA", str(data))
    monkeypatch.setattr(runtime, "DATA", data)
    doc = json.loads(current.read_bytes())
    curtain = dict(label="窗帘1", room_id=1, node_id=12, product_type=6)
    panel = dict(label="开关面板1", room_id=1, node_id=13, product_type=13)
    doc["read_nodes"] = [dict(label="灯1", room_id=1, node_id=2, product_type=3), curtain, panel]
    archive = current.with_name("field.zip")
    archive.write_bytes(b"fixture")
    doc["control"].update(grant="test", grant_mode="repeatable", web_score_key_file="lamp-score.key",
                          lamp_module_zip=archive.name, lamp_module_sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
    runtime.store(current, doc)
    delivery.update(web_score_key="synth-lamp" * 4, profile_sha256=hashlib.sha256(current.read_bytes()).hexdigest())
    credentials.provision(data, current, delivery)
    digest = lambda name: hashlib.sha256(current.with_name(name).read_bytes().strip()).hexdigest()
    policies = data / "LocalDecisionModels"
    primary = policies / "single-lamp/policy.private.json"
    primary.parent.mkdir(parents=True)
    runtime.store(primary, {**doc["target"], "physical_target_confirmed": True, "manual_recovery_verified": True,
                            "owner_token_sha256": digest("owner.key")})
    binding = data / "room.json"
    original = dict(actor=doc["actor"], thread=doc["thread"], host="127.0.0.1", port=18770, room_advice=True,
                    room_lamp_control=True, web_score_key_file=str(current.with_name("lamp-score.key")),
                    service_key=delivery["web_key"])
    runtime.store(binding, original)

    # Only service processes are simulated. Load the real combined configs and write the real enrollment pointer.
    def start(path):
        for kind, config in runtime.validated_configs(path).items():
            runtime.store(data / (kind + ".json"), config)
        runtime.store(data / "enrolled.json", {"profile": str(path)})

    monkeypatch.setattr(runtime, "start", start)
    stopped = []
    monkeypatch.setattr(runtime, "stop", lambda kinds: stopped.append(list(kinds)))
    start(current)
    staged = actuator.stage(binding, "curtain-score.key", "contact-score.key")
    assert staged["created"] == 2 and staged["device_commands_sent"] == 0
    candidate = Path(staged["profile"])
    assert actuator.stage(binding, "curtain-score.key", "contact-score.key")["created"] == 0
    with pytest.raises(FileNotFoundError):
        actuator.activate(binding, candidate)
    assert not stopped and json.loads(binding.read_bytes()) == original

    pending = json.loads(candidate.read_bytes())
    if site_scored_curtain:
        pending["curtain_control"].pop("web_score_key_file")
        candidate = current.with_name("previously-commissioned-site-scored-curtain.json")
        runtime.store(candidate, pending)
    wrong = current.with_name("wrong.json")
    runtime.store(wrong, {**pending, "thread": "other"})
    with pytest.raises(ValueError, match="only add"):
        actuator.activate(binding, wrong)
    assert not stopped
    common = dict(actor=doc["actor"], thread=doc["thread"], gateway_identity=doc["target"]["gateway_identity"],
                  expires_at=doc["expires_at"], web_key_sha256=digest("write.key"))
    for family, scope in (
        ("curtain", {**curtain, "property": "tp", "positions": [0, 5], "physical_target_confirmed": True,
                     "manual_control": "app", "model_key_sha256": digest("model.key"),
                     "owner_token_sha256": digest("owner.key"), "web_score_key_sha256": digest("curtain-score.key")}),
        ("channels", {"web_score_key_sha256": digest("contact-score.key"),
                      "contacts": [{**panel, "channel": 1, "node_channels": [1], "load": "synthetic unloaded",
                                    "physical_target_confirmed": True, "manual_control": "app"}]}),
    ):
        folder = policies / family
        folder.mkdir()
        if family == "curtain" and site_scored_curtain:
            scope.pop("web_score_key_sha256")
        runtime.store(folder / "policy.private.json", {**common, **scope})

    store_file = runtime.store
    def fail_binding(path, value):
        if path == binding:
            raise OSError("Synthetic interruption on publishing the web binding")
        store_file(path, value)
    with monkeypatch.context() as patch:
        patch.setattr(runtime, "store", fail_binding)
        with pytest.raises(OSError, match="interruption"):
            actuator.activate(binding, candidate)
    assert json.loads((data / "enrolled.json").read_bytes())["profile"] == str(current)
    assert json.loads(binding.read_bytes()) == original
    assert "channel_policy_sha256" not in json.loads((data / "turn.json").read_bytes())
    assert all(kinds == ["turn"] for kinds in stopped)
    result = actuator.activate(binding, candidate)
    assert result == {"curtain_enabled": True, "contacts_enabled": True, "device_commands_sent": 0}
    active = json.loads(binding.read_bytes())
    turn = json.loads((data / "turn.json").read_bytes())
    for key in ("curtain_policy_sha256", "channel_policy_sha256", "channel_web_score_key_file"):
        assert active[key] == turn[key]
    assert active["curtain_positions"] == [0, 5]
    assert active["curtain_raw_request"] is True
    if site_scored_curtain:
        assert "curtain_web_score_key_file" not in active and "curtain_web_score_key_file" not in turn
    else:
        assert active["curtain_web_score_key_file"] == turn["curtain_web_score_key_file"]
    assert original.items() <= active.items()
    stops_before_retry = len(stopped)
    assert actuator.activate(binding, candidate) == result and len(stopped) == stops_before_retry
    previous_version = dict(active)
    previous_version.pop("curtain_raw_request")
    runtime.store(binding, previous_version)
    assert actuator.activate(binding, candidate) == result
    assert stopped[stops_before_retry:] == [["turn"]]
    assert json.loads(binding.read_bytes()) == active


def test_review_issue_activate_kelvin_and_preserve_running_grant(site, monkeypatch):
    for folder in ("scripts", "plugins/office-lamp", "packaging/office-windows"):
        monkeypatch.syspath_prepend(str(source.parents[1] / folder))
    import enroll_office_lamp
    import office_site as runtime
    import activate_office_actuators as actuator
    import amend_office_kelvin as amend
    from test_office_kelvin_amendment import events, encode
    from site_property_turn import property_policy

    data, current, delivery = site
    root = data / "LocalDecisionModels"
    monkeypatch.setenv("PROGRAMDATA", str(data))
    monkeypatch.setattr(runtime, "DATA", data)
    doc = json.loads(current.read_bytes())
    lamps = [dict(room_id=1, product_type=3, node_id=i, label=f"Lamp {i}") for i in [1, 2]]
    doc["read_nodes"] = lamps
    archive = current.with_name("fixture.zip")
    archive.write_bytes(b"synthetic field executor")
    doc["control"].update(grant="example", grant_mode="repeatable", web_score_key_file="lamp-score.key",
                          lamp_module_zip=archive.name, lamp_module_sha256=amend.digest(archive.read_bytes()))
    doc["property_control"] = dict(web_key_file="write.key", web_score_key_file="property-score.key")
    runtime.store(current, doc)
    delivery.update(web_score_key="test-lamp" * 5, property_web_score_key="test-property" * 4,
                    profile_sha256=amend.digest(current.read_bytes()))
    credentials.provision(data, current, delivery)

    def key_digest(name):
        return amend.digest(current.with_name(name).read_bytes().strip())

    primary = root / "single-lamp/policy.private.json"
    primary.parent.mkdir(parents=True)
    runtime.store(primary, dict(doc["target"], physical_target_confirmed=True, manual_recovery_verified=True,
                                owner_token_sha256=key_digest("owner.key")))
    path = root / "properties/policy.private.json"
    path.parent.mkdir()
    strip = dict(lamps[0], name="Test Strip", property=amend.KELVIN, baseline=6500, values=[2700, 6500],
                 physical_target_confirmed=True, manual_control="app")
    runtime.store(path, dict(actor=doc["actor"], thread=doc["thread"], expires_at=doc["expires_at"],
                             gateway_identity=doc["target"]["gateway_identity"], properties=[strip],
                             web_key_sha256=key_digest("write.key"), web_score_key_sha256=key_digest("property-score.key")))
    original = path.read_bytes()
    previous = amend.digest(original)
    binding = data / "binding.json"
    runtime.store(binding, dict(actor=doc["actor"], thread=doc["thread"], host="127.0.0.1", port=18770,
                                room_advice=True, room_lamp_control=True, property_control=True,
                                property_policy_sha256=previous, service_key=delivery["web_key"],
                                web_score_key_file=str(current.with_name("lamp-score.key"))))

    def start(profile):
        for kind, cfg in runtime.validated_configs(profile).items():
            runtime.store(data / (kind + ".json"), cfg)
        runtime.store(data / "enrolled.json", {"profile": str(profile)})

    monkeypatch.setattr(runtime, "start", start)
    stopped = []
    monkeypatch.setattr(runtime, "stop", stopped.extend)
    start(current)
    names = {1: "Test Strip", 2: "Test Spot"}

    class Reader:
        def query(self, method, node=None):
            if method == "gateway_get.topology":
                return [dict(nt=2, roomid=1, id=i, n=name) for i, name in names.items()]
            assert method == "gateway_get.node"
            return [dict(id=node, nt=2, pt=3, o=True, n=names[node],
                         params=dict(p=False, l=100, ct=6500 if node == 1 else 4000))]

    monkeypatch.setattr(amend, "registered_gateway_reader", lambda _: Reader())
    # Synthetic, ordinary-user-owned test directory. Deployment owner ACLs have
    # their own test in test_office_actuator_enrollment.
    monkeypatch.setattr(enroll_office_lamp, "grant_runtime_read", lambda p: None)
    witness = data / "witness.jsonl"
    witness.write_bytes(encode(events()))
    args = (runtime, root, current, witness, "Test Spot", previous)
    review = amend.run(*args)
    assert review["status"] == "review_ready" and review["device_commands_sent"] == 0
    assert list(path.parent.glob("revision-*")) == []
    with pytest.raises(ValueError, match="confirmed review"):
        amend.run(*args, "f" * 64)
    issued = amend.run(*args, review["review_sha256"])
    assert issued == amend.run(*args, review["review_sha256"])
    candidate = Path(issued["profile"])
    assert path.read_bytes() == original
    assert json.loads((data / "turn.json").read_bytes())["property_policy_sha256"] == previous
    assert amend.digest(current.read_bytes()) == delivery["profile_sha256"]
    assert set(json.loads(candidate.read_bytes())["property_control"]) == {
        "web_key_file", "web_score_key_file", "amendment_sha256"}
    wrong = current.with_name("wrong.json")
    runtime.store(wrong, {**json.loads(candidate.read_bytes()), "expires_at": doc["expires_at"] + 1})
    with pytest.raises(ValueError, match="rest of the employee profile"):
        actuator.activate(binding, wrong)
    with monkeypatch.context() as patch:
        store = runtime.store
        def interrupt(file, value):
            if file == binding:
                raise OSError("synthetic interrupted activation")
            store(file, value)
        patch.setattr(runtime, "store", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            actuator.activate(binding, candidate)
    assert json.loads((data / "enrolled.json").read_bytes())["profile"] == str(current)
    assert json.loads(binding.read_bytes())["property_policy_sha256"] == previous
    assert actuator.activate(binding, candidate)["properties_enabled"] is True
    assert actuator.activate(binding, candidate)["device_commands_sent"] == 0
    turn = json.loads((data / "turn.json").read_bytes())
    assert json.loads(binding.read_bytes())["property_policy_sha256"] == turn["property_policy_sha256"] == issued["policy_sha256"]
    effective = property_policy(turn)
    assert effective["properties"][0] == strip and effective["expires_at"] == doc["expires_at"]
    assert effective["properties"][1]["values"] == [2700, 4000, 4500]
    assert json.loads(binding.read_bytes())["room_property_receipts"] is True
    assert json.loads(binding.read_bytes())["lamp_kelvin_choices"] == {
        strip["label"]: [2700, 6500], lamps[1]["label"]: [2700, 4000, 4500]}
    assert path.read_bytes() == original and set(stopped) == {"turn"}
    activated = json.loads(binding.read_bytes())
    legacy = {k: v for k, v in activated.items() if k not in ("room_property_receipts", "lamp_kelvin_choices")}
    legacy["curtain_raw_request"] = False
    start_count = []
    monkeypatch.setattr(runtime, "start", start_count.append)
    stop_count = len(stopped)
    runtime.store(binding, {**legacy, "property_policy_sha256": "0" * 64})
    with pytest.raises(ValueError, match="active property grant"):
        actuator.sync_properties(binding)
    runtime.store(binding, legacy)
    assert actuator.sync_properties(binding) == {"updated": True, "kelvin_lamps": 2, "device_commands_sent": 0}
    assert json.loads(binding.read_bytes()) == {**activated, "curtain_raw_request": False}
    assert actuator.sync_properties(binding)["updated"] is False
    assert not start_count and len(stopped) == stop_count
