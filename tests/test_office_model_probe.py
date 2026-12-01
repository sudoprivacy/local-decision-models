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
