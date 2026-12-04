"""Collect an aggregate inventory on a currently enrolled Windows gateway host."""

import argparse
import hashlib
import json
import os
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from ldm.site_approval import approval_active

from ldm.yeelight import YeelightReader
from ldm.yeelight_discovery import discover_gateways

KINDS = {3: "色温灯", 6: "窗帘", 7: "双路继电器", 13: "开关面板", 138: "移动照度传感器"}


def summarize(inventory):
    nodes = inventory["nodes"]
    ids = [n["id"] for n in nodes]
    if any(type(i) is not int or i <= 0 for i in ids) or len(set(ids)) != len(nodes):
        raise ValueError("Invalid or duplicated inventory IDs")
    groups = {}
    for node in nodes:
        kind = node.get("pt")
        if type(kind) is not int:
            kind = None
        online = node.get("o")
        group = groups.setdefault(kind, Counter())
        group["count"] += 1
        group["online" if online is True else "offline" if online is False else "unknown"] += 1
    return {
        "observed_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "counts": {k: len(v) for k, v in inventory.items()},
        "node_types": [{"product_type": pt, **counts} for pt, counts in groups.items()],
        "physical_commands_sent": 0,
    }


def read_targets(nodes, topology, room):
    targets = []
    counts = Counter()
    for node in sorted(nodes, key=lambda n: n["id"]):
        product = node.get("pt")
        rows = [r for r in topology if r.get("nt") == 2 and r.get("id") == node["id"]]
        if len(rows) != 1 or rows[0].get("roomid") != room or product not in KINDS:
            raise ValueError("Review changed inventory before enrolling room readings")
        counts[product] += 1
        targets.append(
            {
                "node_id": node["id"],
                "room_id": room,
                "product_type": product,
                "label": KINDS[product] + str(counts[product]),
            }
        )
    return targets


def stage(data, cfg, targets):
    from provision_office_lamp_credentials import require_private_paths

    folder = data / "read-profile"
    pointer = data / "enrolled.json"
    require_private_paths([data, folder, pointer])
    previous = Path(json.loads(pointer.read_bytes())["profile"])
    if previous.parent != folder or previous.resolve(strict=True) != previous:
        raise ValueError("Unexpected active profile location")
    require_private_paths([previous])
    profile = json.loads(previous.read_bytes())
    if any(k in profile for k in ("control", "curtain_control", "channel_control")) or any(
        profile[k] != cfg[k] for k in ("actor", "thread", "expires_at")
    ):
        raise ValueError("Expected the current read-only enrollment")
    if any(
        profile["target"].get(k) != cfg[k] for k in ("gateway_identity", "room_id", "node_id", "product_type")
    ):
        raise ValueError("Gateway binding changed")
    profile["read_nodes"] = targets
    content = json.dumps(profile, ensure_ascii=True).encode()
    new = folder / ("room-read-" + hashlib.sha256(content).hexdigest()[:16] + ".json")
    try:
        with new.open("xb") as out:
            out.write(content)
    except FileExistsError:
        require_private_paths([new])
        if new.read_bytes() != content:
            raise ValueError("An existing profile revision differs") from None
    require_private_paths([new])
    return new.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage-room-reads",
        action="store_true",
        help="Prepare a new read-only profile listing current devices in the enrolled room",
    )
    args = parser.parse_args()
    data = Path(os.environ["LOCALAPPDATA"]) / "LocalDecisionModels/OfficeGateway"
    cfg = json.loads((data / "status.json").read_bytes())
    if not approval_active(cfg):
        raise ValueError("Site enrollment expired")
    gateways = discover_gateways(interface=cfg.get("interface")).gateways
    matches = [g for g in gateways if g.identity == cfg["gateway_identity"]]
    if len(matches) != 1 or sum(g.host == matches[0].host for g in gateways) != 1:
        raise ValueError("Enrolled gateway unavailable or ambiguous")
    reader = YeelightReader(matches[0].host)
    inventory = reader.inventory()
    result = summarize(inventory)
    if args.stage_room_reads:
        from office_site import installation_lock

        with installation_lock():
            if cfg != json.loads((data / "status.json").read_bytes()) or not approval_active(cfg):
                raise ValueError("Enrollment changed during inventory")
            result["staged_read_profile"] = stage(
                data,
                cfg,
                read_targets(inventory["nodes"], reader.query("gateway_get.topology"), cfg["room_id"]),
            )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
