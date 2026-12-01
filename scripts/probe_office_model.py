"""Check an office model connection and optionally register its verified HTTPS origin."""

import argparse
import hashlib
import ipaddress
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

from provision_office_lamp_credentials import require_private_paths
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


def https_origin(value):
    if not isinstance(value, str) or not re.fullmatch(r"https://[A-Za-z0-9.\-]+(?::[0-9]+)?/?", value):
        raise ValueError("Supply an approved HTTPS DNS origin with no path or credentials")
    dest = urlsplit(value)
    if not dest.hostname or not all(
        re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
        for label in dest.hostname.split(".")
    ) or dest.port == 0:
        raise ValueError("Invalid model host or port")
    return f"https://{dest.hostname}" + (f":{dest.port}" if dest.port not in (None, 443) else "")


def check_decisions(config):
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
        if advice["model_action"] != expected or type(advice["inference_ms"]) is not int or advice["inference_ms"] < 0:
            raise ValueError("Unexpected decision for the fixed observation")


def register_endpoint(folder, key, origin):
    origin = https_origin(origin)
    require_private_paths([folder, key.parent, key])
    secret = key.read_bytes().strip()
    if not re.fullmatch(rb"[!-~]{32,512}", secret):
        raise ValueError("Invalid dedicated model credential")
    fingerprint = hashlib.sha256(secret).hexdigest()
    check_decisions({"model_origin": origin, "model_key_file": str(key), "model_key_sha256": fingerprint})
    if hashlib.sha256(key.read_bytes().strip()).hexdigest() != fingerprint:
        raise ValueError("The model credential changed during verification")
    data = json.dumps({"origin": origin, "model_key_sha256": fingerprint}, sort_keys=True).encode("ascii")
    digest = hashlib.sha256(data).hexdigest()
    dest = folder / f"model-endpoint-{digest}.json"
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as pending:
        path = Path(pending.name)
        pending.write(data)
    try:
        try:
            # The Windows installer uses no-replace rename to publish complete private records.
            os.rename(path, dest)
        except FileExistsError:
            pass
    finally:
        path.unlink(missing_ok=True)
    if registered_endpoint(folder, key, digest)["model_origin"] != origin:
        raise ValueError("Model endpoint registration did not persist")
    return digest


def registered_endpoint(folder, key, digest):
    if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("Invalid model endpoint receipt digest")
    path = folder / f"model-endpoint-{digest}.json"
    require_private_paths([folder, path, key.parent, key])
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Model endpoint receipt changed")
    record = json.loads(raw)
    if hashlib.sha256(key.read_bytes().strip()).hexdigest() != record["model_key_sha256"]:
        raise ValueError("Model endpoint registered for a different credential")
    return {"model_origin": https_origin(record["origin"]), "model_key_sha256": record["model_key_sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--node-id", help="Stable Tailscale ID independently obtained from the enrolled DGX")
    mode.add_argument("--enroll-https", help="HTTPS origin approved by the model credential issuer")
    parser.add_argument("--model-key-file", type=Path, help="Protected credential issued for that origin")
    args = parser.parse_args()
    folder = Path(os.environ["LOCALAPPDATA"]) / "LocalDecisionModels/OfficeGateway/read-profile"
    if args.enroll_https:
        if not args.model_key_file:
            parser.error("--enroll-https requires --model-key-file")
        digest = register_endpoint(folder, args.model_key_file.absolute(), args.enroll_https)
        print(json.dumps({"model_endpoint_sha256": digest, "device_commands": 0}))
    else:
        cli = Path(os.environ["ProgramFiles"]) / "Tailscale/tailscale.exe"
        status = subprocess.check_output([cli, "status", "--json"], timeout=15)
        host = peer_host(json.loads(status), args.node_id)
        key = args.model_key_file or folder / "model.key"
        check_decisions({"model_origin": "https://" + host, "model_key_file": str(key)})


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
