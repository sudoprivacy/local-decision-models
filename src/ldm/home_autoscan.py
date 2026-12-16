"""Refresh a private room configuration when a provisioned terminal joins a Yeelight LAN."""

import argparse
import os
import socket
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import psutil

from .contracts import DomainError
from .data import atomic_json
from .home_connect import home_connect


def scan_once(root, adapter=None):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    checked = datetime.now(UTC)
    snapshot = {"checked_at": checked.isoformat(), "read_targets": 0, "rooms": 0, "unresolved": 0}
    try:
        address = None
        if adapter:
            addresses = [
                r.address for r in psutil.net_if_addrs().get(adapter, ()) if r.family == socket.AF_INET
            ]
            if len(addresses) != 1:
                raise DomainError("configured_adapter_has_no_unique_ipv4")
            address = addresses[0]
        result = home_connect(root, address)
        configs = [r.get("configuration", {}).get("mosswork_setup", {}) for r in result["gateways"]]
        snapshot["read_targets"] = sum(c.get("read_targets", 0) for c in configs)
        snapshot["rooms"] = sum(c.get("rooms", 0) for c in configs)
        snapshot["unresolved"] = sum(c.get("unresolved_items", 0) for c in configs)
        snapshot["gateways"] = result["gateways_connected"]
        ready = (
            result["status"] == "read_only_connected"
            and configs
            and all(c.get("read_targets") and not c.get("oversized_rooms") for c in configs)
        )
        status = "ready" if ready and not snapshot["unresolved"] else result["status"]
        if status == "read_only_connected":
            status = "inventory_needs_review"
    except DomainError as exc:
        status = exc.code
    delay = 60 if status == "ready" else 15
    snapshot.update(status=status, valid_until=(checked + timedelta(seconds=delay + 45)).isoformat())
    atomic_json(root / "readiness.json", snapshot)
    return delay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--adapter", default=os.environ.get("LDM_LAN_ADAPTER") or None)
    args = parser.parse_args()
    if args.root.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        parser.error("The inventory directory must be outside the application source")
    while True:
        time.sleep(scan_once(args.root, args.adapter))


if __name__ == "__main__":
    main()
