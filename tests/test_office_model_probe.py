import json
import socket
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import probe_office_model as probe


@pytest.fixture
def status(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: [(None, None, None, "", ("100.64.0.7", 443))])
    return {
        "BackendState": "Running",
        "MagicDNSSuffix": "example.ts.net",
        "Peer": {
            "test": {
                "ID": "approved",
                "Online": True,
                "DNSName": "model.example.ts.net.",
                "TailscaleIPs": ["100.64.0.7"],
            }
        },
    }


def test_uses_registered_peer_name(status):
    assert probe.peer_host(status, "approved") == "model.example.ts.net"


@pytest.mark.parametrize(
    "field,value",
    [
        ("ID", "other"),
        ("Online", False),
        ("DNSName", "model.example.ts.net.invalid"),
        ("TailscaleIPs", ["100.64.0.8"]),
    ],
)
def test_rejects_unverified_peer_before_request(status, field, value):
    status["Peer"]["test"][field] = value
    with pytest.raises(ValueError):
        probe.peer_host(status, "approved")


@pytest.mark.parametrize("origin", [
    "http://registered.example", "https://registered.example/v1", "https://a@registered.example",
    "https://registered.example?x=1", "https://registered.example#fragment", "https://registered.example:0",
])
def test_no_credentials_sent_to_an_invalid_origin(origin, tmp_path):
    with pytest.raises(ValueError):
        probe.register_endpoint(tmp_path, tmp_path / "absent.key", origin)


def test_endpoint_requires_both_decisions_and_the_enrolled_credential(tmp_path, monkeypatch):
    key = tmp_path / "model.key"
    key.write_bytes(b"k" * 48)
    monkeypatch.setattr(probe, "require_private_paths", lambda paths: [p.stat() for p in paths])
    replies = {False: "turn_on", True: "turn_on"}
    calls = []

    def score(config, text, power):
        assert config["model_origin"] == "https://registered.example"
        calls.append(power)
        return {"model": "home-decision-9b", "model_action": replies[power], "executed": False, "inference_ms": 450}

    monkeypatch.setattr(probe, "model_advice", score)
    with pytest.raises(ValueError, match="Unexpected decision"):
        probe.register_endpoint(tmp_path, key, "https://registered.example")
    assert not list(tmp_path.glob("model-endpoint-*.json"))
    replies[True] = "keep"
    digest = probe.register_endpoint(tmp_path, key, "https://REGISTERED.example:443/")
    assert calls == [False, True, False, True]
    endpoint = probe.registered_endpoint(tmp_path, key, digest)
    assert endpoint["model_origin"] == "https://registered.example"
    key.write_bytes(b"z" * 48)
    with pytest.raises(ValueError, match="different credential"):
        probe.registered_endpoint(tmp_path, key, digest)
    from site_lamp_turn import model_decision

    with pytest.raises(ValueError, match="active model credential"):
        model_decision({**endpoint, "model_key_file": str(key)}, "test", "test", {})
    (tmp_path / f"model-endpoint-{digest}.json").write_text("{}")
    with pytest.raises(ValueError, match="receipt changed"):
        probe.registered_endpoint(tmp_path, key, digest)


@pytest.mark.skipif(sys.platform != "win32", reason="Installed Windows site configuration")
@pytest.mark.parametrize("kind", ["lamp", "curtain", "status"])
def test_site_loads_enrolled_origin_only_for_a_control_service(kind, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "packaging/office-windows"))
    import office_site

    folder = tmp_path / "read-profile"
    folder.mkdir()
    key = folder / "model.key"
    key.write_bytes(b"m" * 40)
    monkeypatch.setattr(probe, "require_private_paths", lambda paths: [p.stat() for p in paths])
    monkeypatch.setattr(probe, "check_decisions", lambda config: None)
    digest = probe.register_endpoint(folder, key, "https://registered.example")
    profile = folder / "profile.json"
    opts = {"curtain_control": {}} if kind == "curtain" else {}
    profile.write_text(json.dumps({**opts, "model_endpoint_sha256": digest}))
    turn = {"model_key_file": str(key), "model_origin": "http://127.0.0.1:18769"}
    monkeypatch.setattr(office_site, "DATA", tmp_path)
    monkeypatch.setattr(office_site, "lamp_configs", lambda *args: {"turn": turn} if kind == "lamp" else {})
    monkeypatch.setattr(office_site, "add_curtain_config", lambda configs, *args: configs.update(turn=turn))
    if kind == "status":
        with pytest.raises(ValueError, match="configured control service"):
            office_site.validated_configs(profile)
    else:
        assert office_site.validated_configs(profile)["turn"]["model_origin"] == "https://registered.example"
