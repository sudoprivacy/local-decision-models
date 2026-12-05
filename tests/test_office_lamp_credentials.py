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
