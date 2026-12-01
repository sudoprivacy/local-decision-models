"""Score two fixed observations through an enrolled Tailscale model peer on office Windows."""

import argparse
import ipaddress
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

from site_lamp_turn import model_advice


def peer_host(status, node_id):
    if status.get("BackendState") != "Running":
        raise ValueError("The office Tailscale client is not connected")
    peers = [p for p in (status.get("Peer") or {}).values() if p.get("ID") == node_id]
    if len(peers) != 1 or not peers[0].get("Online"):
        raise ValueError("The approved model node is not visible and online")
    peer = peers[0]
    suffix = (status.get("MagicDNSSuffix") or "").rstrip(".").lower()
    host = (peer.get("DNSName") or "").rstrip(".").lower()
    label, _, domain = host.partition(".")
    if not suffix.endswith(".ts.net") or domain != suffix or not re.fullmatch(r"[a-z0-9-]{1,63}", label):
        raise ValueError("The model has no DNS name in the office tailnet")
    expected = {ipaddress.ip_address(ip) for ip in peer["TailscaleIPs"]}
    resolved = {
        ipaddress.ip_address(row[4][0]) for row in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    }
    if not resolved or not resolved <= expected:
        raise ValueError("The model's DNS addresses differ from its registered peer addresses")
    return host


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--node-id", required=True, help="Stable ID independently obtained from the enrolled DGX"
    )
    args = parser.parse_args()
    cli = Path(os.environ["ProgramFiles"]) / "Tailscale/tailscale.exe"
    status = subprocess.check_output([cli, "status", "--json"], timeout=15)
    host = peer_host(json.loads(status), args.node_id)
    key = Path(os.environ["LOCALAPPDATA"]) / "LocalDecisionModels/OfficeGateway/read-profile/model.key"
    config = {"model_origin": "https://" + host, "model_key_file": str(key)}
    for power, expected in [(False, "turn_on"), (True, "keep")]:
        start = time.monotonic()
        advice = model_advice(config, "打开办公室演示灯", power)
        elapsed = round((time.monotonic() - start) * 1000)
        print(
            json.dumps(
                {
                    "observation": "synthetic",
                    "power_before": power,
                    "expected": expected,
                    "model": advice["model"],
                    "model_action": advice["model_action"],
                    "executed": advice["executed"],
                    "inference_ms": advice["inference_ms"],
                    "office_request_ms": elapsed,
                }
            ),
            flush=True,
        )
        if advice["model_action"] != expected:
            raise ValueError("Unexpected decision for the fixed observation")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
