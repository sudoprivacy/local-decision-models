"""Exercise preparation, selective issuance, and the installed site consumer without hardware writes."""

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows deployment and ACLs")


@pytest.fixture
def site(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "plugins/office-lamp"))
    monkeypatch.syspath_prepend(str(root / "scripts"))
    monkeypatch.syspath_prepend(str(root / "packaging/office-windows"))
    import enroll_office_actuators as tool
    import enroll_office_lamp
    import office_site

    data = tmp_path / "site"
    data.mkdir()
    sid = subprocess.check_output(["whoami", "/user", "/fo", "csv", "/nh"]).decode("mbcs").split('"')[-2]
    subprocess.run(["icacls", data, "/inheritance:r", "/grant:r", f"*{sid}:(OI)(CI)F"], check=True)
    folder = data / "read-profile"
    folder.mkdir()
    policy_root = data / "LocalDecisionModels"
    policy_root.mkdir()
    monkeypatch.setenv("PROGRAMDATA", str(data))
    monkeypatch.setattr(office_site, "DATA", data)
    target = {"room_id": 1, "node_id": 71, "product_type": 13, "gateway_identity": "synthetic"}
    inventory = [
        {"room_id": 1, "node_id": 71, "product_type": 13, "label": "开关面板1"},
        {"room_id": 1, "node_id": 81, "product_type": 6, "label": "窗帘1"},
    ]
    common = dict(actor="user", thread="thread", expires_at=int(time.time()) + 1200, read_nodes=inventory)
    (data / "status.json").write_bytes(
        json.dumps({**common, **target, "status_key_file": str(folder / "status.key")}).encode()
    )
    for name in ("status", "web", "model", "owner", "score"):
        (folder / (name + ".key")).write_bytes(name.encode() * 48)
    profile = folder / "candidate.json"
    doc = dict(schema_version=1, **common, target=target, status_key_file="status.key")
    params = {71: {"1-sp": True, "2-sp": False}, 81: {"cp": 62, "tp": 62, "rs": 1}}

    class Reader:
        def query(self, method, node=None):
            if method == "gateway_get.topology":
                return [{"nt": 2, "id": i, "roomid": 1} for i in params]
            assert method == "gateway_get.node"
            return [{"id": node, "pt": 13 if node == 71 else 6, "o": True, "params": params[node]}]

    monkeypatch.setattr(tool, "registered_gateway_reader", lambda s: Reader())

    def enroll(kind, issue=False, previous_digest=None):
        if not profile.exists():
            section = {"web_key_file": "web.key", "web_score_key_file": "score.key"}
            if kind == "curtain":
                section.update(owner_token_file="owner.key", model_key_file="model.key")
            doc[{"curtain": "curtain_control", "channels": "channel_control", "properties": "property_control"}[kind]] = section
            profile.write_bytes(json.dumps(doc).encode())
        return tool.commission(data, policy_root, profile, kind, issue, previous_digest)

    # This fixture's private directory is owned by the non-elevated test user.
    # Track the signed-policy publication separately from the inventory and ACL checks.
    published = []
    monkeypatch.setattr(enroll_office_lamp, "grant_runtime_read", published.append)
    return enroll, profile, policy_root, office_site, params, published


def test_review_install_and_read_property_policy_with_native_profile(site):
    enroll, profile, root, office_site, params, _ = site
    params[71]["0-blp"] = False
    prepared = enroll("properties")
    review_file = profile.parent / prepared["review"]
    review = json.loads(review_file.read_bytes())
    row, = review["targets"]
    assert row["property"] == "backlight_on" and row["baseline"] is False
    assert row["node_channels"] == [1, 2]
    assert row["physical_target_confirmed"] is False and row["values"] == []
    row.update(physical_target_confirmed=True, manual_control="app", values=[True])
    review_file.write_bytes(json.dumps(review).encode())
    with pytest.raises(ValueError, match="restoration"):
        enroll("properties", True)
    row["values"].append(False)
    review_file.write_bytes(json.dumps(review).encode())
    issued = enroll("properties", True)
    turn = office_site.validated_configs(profile)["turn"]
    assert issued["approved"] == 1 and issued["device_commands_sent"] == 0
    assert turn["property_policy_sha256"] == issued["policy_sha256"]
    assert not (root / "channels/policy.private.json").exists()


@pytest.mark.parametrize("kind", ["curtain", "channels"])
def test_review_and_installed_consumer(site, kind):
    enroll, profile, policy_root, office_site, params, published = site
    result = enroll(kind)
    path = profile.parent / result["review"]
    review = json.loads(path.read_bytes())
    assert all(item["physical_target_confirmed"] is False for item in review["targets"])
    with pytest.raises(ValueError, match="No physically confirmed"):
        enroll(kind, True)
    policy_file = policy_root / kind / "policy.private.json"
    assert not policy_file.exists()
    selected = review["targets"][0]
    selected.update(physical_target_confirmed=True, manual_control="wall")
    if kind == "curtain":
        assert review["position_at_prepare"] == 62
        selected["positions"] = [20]
        path.write_bytes(json.dumps(review).encode())
        with pytest.raises(ValueError, match="restoration"):
            enroll(kind, True)
        selected["positions"].append(62)
    else:
        path.write_bytes(json.dumps(review).encode())
        with pytest.raises(PermissionError, match="load"):
            enroll(kind, True)
        selected["load"] = "Synthetic test lamp"
    path.write_bytes(json.dumps(review).encode())
    assert enroll(kind)["review"] == path.name
    assert json.loads(path.read_bytes()) == review
    issued = enroll(kind, True)
    assert issued["approved"] == 1 and issued["device_commands_sent"] == 0
    assert len(published) == 1 and published[0].parent == policy_file.parent
    assert enroll(kind, True) == issued
    assert published[-1] == policy_file
    turn = office_site.validated_configs(profile)["turn"]
    digest_field = ("channel" if kind == "channels" else kind) + "_policy_sha256"
    assert turn[digest_field] == issued["policy_sha256"]
    raw = policy_file.read_bytes()
    if kind == "channels":
        assert len(json.loads(raw)["contacts"]) == 1
        selected["load"] = "Different load"
    else:
        selected["positions"].append(100)
    path.write_bytes(json.dumps(review).encode())
    with pytest.raises(ValueError, match="preserved"):
        enroll(kind, True)
    assert policy_file.read_bytes() == raw


def test_stale_contact_review(site):
    enroll, profile, policy_root, _, params, _ = site
    review = profile.parent / enroll("channels")["review"]
    doc = json.loads(review.read_bytes())
    doc["targets"][0].update(physical_target_confirmed=True, manual_control="wall", load="Test")
    doc["targets"][0]["node_id"] = 82
    review.write_bytes(json.dumps(doc).encode())
    with pytest.raises(ValueError, match="differ"):
        enroll("channels", True)
    del params[71]["2-sp"]
    with pytest.raises(FileNotFoundError):
        enroll("channels", True)
    assert not (policy_root / "channels/policy.private.json").exists()


def test_issue_field_survey_matches_all_live_contacts_and_preserves_review(site):
    import hashlib
    import enroll_office_actuators as tool

    enroll, profile, root, office_site, _, _ = site
    review_file = profile.parent / enroll("channels")["review"]
    original = review_file.read_bytes()
    rows = json.loads(original)["targets"]
    contacts = [
        {k: row[k] for k in ("room_id", "node_id", "product_type", "channel", "label")}
        | {"physical_target_confirmed": True, "manual_control": "app", "load": "Unloaded test contact"}
        for row in reversed(rows)
    ]
    survey = {"schema_version": 1, "gateway_identity": "synthetic", "contacts": contacts}
    source = profile.parent / "field-survey.json"

    def issue(document, sha=None, previous=None):
        raw = json.dumps(document).encode()
        source.write_bytes(raw)
        return tool.commission(
            office_site.DATA, root, profile, "channels", True, previous_digest=previous,
            contact_survey=(source, sha or hashlib.sha256(raw).hexdigest()),
        )

    for altered, sha, error in [
        (survey, "0" * 64, "SHA-256"),
        ({**survey, "gateway_identity": "other"}, None, "gateway"),
        ({**survey, "contacts": contacts[:1]}, None, "missing"),
        ({**survey, "contacts": contacts + contacts[:1]}, None, "Duplicate"),
        ({**survey, "contacts": [contacts[0], {**contacts[1], "label": "Other"}]}, None, "changed"),
    ]:
        with pytest.raises(ValueError, match=error):
            issue(altered, sha)
        assert not (root / "channels/policy.private.json").exists()
        assert review_file.read_bytes() == original
    manual = json.loads(original)
    manual["targets"][0].update(physical_target_confirmed=True, load="Different load", manual_control="wall")
    review_file.write_bytes(json.dumps(manual).encode())
    with pytest.raises(ValueError, match="conflicts"):
        issue(survey)
    review_file.write_bytes(original)
    result = issue(survey)
    assert result["approved"] == 2 and result["device_commands_sent"] == 0
    assert issue(survey) == result
    assert review_file.read_bytes() == original
    assert office_site.validated_configs(profile)["turn"]["channel_policy_sha256"] == result["policy_sha256"]
    path = root / "channels/policy.private.json"
    expired = json.loads(path.read_bytes())
    expired["expires_at"] = time.time() - 1
    raw = json.dumps(expired).encode()
    path.write_bytes(raw)
    prior = hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError, match="same employee"):
        issue({**survey, "contacts": [{**row, "load": "Another load"} for row in contacts]}, previous=prior)
    assert path.read_bytes() == raw
    renewed = issue(survey, previous=prior)
    assert renewed["approved"] == 2 and renewed["device_commands_sent"] == 0
    assert path.with_name(f"expired-{prior}.private.json").read_bytes() == raw


def test_expired_curtain_renewal_preserves_evidence_and_requires_identical_scope(site, monkeypatch):
    import hashlib
    import enroll_office_actuators as tool

    enroll, profile, policy_root, office_site, _, _ = site
    review_file = profile.parent / enroll("curtain")["review"]
    review = json.loads(review_file.read_bytes())
    item = review["targets"][0]
    item.update(physical_target_confirmed=True, manual_control="app", positions=[62, 65])
    review_file.write_bytes(json.dumps(review).encode())
    original = enroll("curtain", True)
    path = policy_root / "curtain" / "policy.private.json"
    with pytest.raises(ValueError, match="Only an expired"):
        enroll("curtain", True, original["policy_sha256"])
    expired = json.loads(path.read_bytes())
    expired["expires_at"] = time.time() - 1
    raw = json.dumps(expired).encode()
    path.write_bytes(raw)
    prior = hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError, match="selected revision"):
        enroll("curtain", True, "0" * 64)
    item["positions"].append(100)
    review_file.write_bytes(json.dumps(review).encode())
    with pytest.raises(ValueError, match="same employee"):
        enroll("curtain", True, prior)
    assert path.read_bytes() == raw
    item["positions"].pop()
    review_file.write_bytes(json.dumps(review).encode())
    with monkeypatch.context() as patch:
        def interrupt_publication(*args, **kwargs):
            raise OSError("interrupted publication")
        patch.setattr(tool, "save_once", interrupt_publication)
        with pytest.raises(OSError, match="interrupted publication"):
            enroll("curtain", True, prior)
    assert not path.exists()
    renewed = enroll("curtain", True, prior)
    assert (path.parent / f"expired-{prior}.private.json").read_bytes() == raw
    assert renewed["policy_sha256"] == office_site.validated_configs(profile)["turn"]["curtain_policy_sha256"]
    assert renewed["device_commands_sent"] == 0
    assert enroll("curtain", True, prior) == renewed


@pytest.mark.parametrize("kind", ["curtain", "channels"])
def test_unreadable_policy_is_not_published(site, monkeypatch, kind):
    import enroll_office_lamp

    enroll, profile, policy_root, _, _, _ = site
    review = profile.parent / enroll(kind)["review"]
    doc = json.loads(review.read_bytes())
    item = doc["targets"][0]
    item.update(physical_target_confirmed=True, manual_control="app")
    if kind == "curtain":
        item["positions"] = [doc["position_at_prepare"], 0]
    else:
        item["load"] = "Synthetic bench light"
    review.write_bytes(json.dumps(doc).encode())

    def refuse_publication(path):
        raise PermissionError("Policy cannot be published for the service user")

    monkeypatch.setattr(enroll_office_lamp, "grant_runtime_read", refuse_publication)
    with pytest.raises(PermissionError, match="published"):
        enroll(kind, True)
    assert not (policy_root / kind / "policy.private.json").exists()


def test_writable_policy_directory_fails_real_windows_publication(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    from enroll_office_lamp import save_once

    folder = tmp_path / "curtain"
    folder.mkdir()
    sid = subprocess.check_output(["whoami", "/user", "/fo", "csv", "/nh"]).decode("mbcs").split('"')[-2]
    subprocess.run(["icacls", folder, "/inheritance:r", "/grant:r", f"*{sid}:(OI)(CI)F"], check=True)
    policy = folder / "policy.private.json"
    with pytest.raises(PermissionError, match="administrator-owned"):
        save_once(policy, {"positions": [0, 5]}, readable_policy=True)
    assert list(folder.iterdir()) == []
