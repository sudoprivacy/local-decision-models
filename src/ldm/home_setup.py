"""Generate private MossWork read bindings and commissioning drafts from one gateway."""

from collections import defaultdict

from .contracts import DomainError

# Families handled by the office status service and employee plugin.
ROOM_LABELS = {3: "色温灯", 6: "窗帘", 7: "双路继电器", 13: "开关面板", 138: "移动照度传感器"}


def room_setup(profile, topology, aliases):
    """Keep issued alias numbers reserved across scans, including when a device disappears."""
    numbers = defaultdict(set)
    if not isinstance(topology, list):
        raise DomainError("home_setup_invalid_inventory")
    families = {str(k) for k in ROOM_LABELS}
    for key, number in aliases.items():
        family, sep, node = key.partition("/")
        if (
            not sep
            or family not in families
            or not node.isascii()
            or not node.isdecimal()
            or type(number) is not int
            or number < 1
            or number in numbers[family]
        ):
            raise DomainError("home_setup_invalid_alias_registry")
        numbers[family].add(number)
    by_node = defaultdict(list)
    for entry in topology:
        if not isinstance(entry, dict):
            raise DomainError("home_setup_invalid_inventory")
        if type(entry.get("id")) is int and type(entry.get("nt")) is int and entry["nt"] == 2:
            by_node[entry["id"]].append(entry)

    rooms, reviews, unresolved = {}, [], []
    room_rows = profile["collections"]["rooms"]
    listed_rooms = {int(r["ref"].rsplit("/", 1)[1]) for r in room_rows or []}
    devices = [(int(row["ref"].rsplit("/", 1)[1]), row) for row in profile["collections"]["nodes"] or []]
    for node, row in sorted(devices, key=lambda item: item[0]):
        pt = row["product_type"]
        matches = by_node[node]
        room = matches[0].get("roomid") if len(matches) == 1 else None
        if pt not in ROOM_LABELS:
            reason = "no_mosswork_template"
        elif (
            type(room) is not int
            or room < 0
            or (room > 0 and room_rows is not None and room not in listed_rooms)
            or type(matches[0].get("pt", pt)) is not int
            or matches[0].get("pt", pt) != pt
        ):
            reason = "unverified_room_or_type"
        else:
            reason = None
        if reason:
            unresolved.append({"node_id": node, "product_type": pt, "reason": reason})
            continue

        key = f"{pt}/{node}"
        if key not in aliases:
            used = numbers[str(pt)]
            aliases[key] = max(used, default=0) + 1
            used.add(aliases[key])
        label = ROOM_LABELS[pt] + str(aliases[key])
        binding = {"label": label, "node_id": node, "room_id": room, "product_type": pt}
        rooms.setdefault(room, []).append(binding)
        if pt == 138:
            continue
        review = {**binding, "physical_target_confirmed": False, "manual_control": None}
        if pt in (7, 13):
            channels = sorted(map(int, row["state"]["channel_power"]))
            reviews.extend(
                {**review, "channel": ch, "node_channels": channels, "load": None} for ch in channels
            )
            if not channels:
                unresolved.append({"node_id": node, "product_type": pt, "reason": "no_reported_channels"})
        elif pt == 6:
            reviews.append({**review, "positions": []})
        else:
            reviews.append(review)
    return {
        "rooms": [
            {"room_id": room, "read_nodes": devices, "within_site_limit": len(devices) <= 64}
            for room, devices in sorted(rooms.items())
        ],
        "actuator_review": reviews,
        "needs_review": unresolved,
        "control_permission_granted": False,
    }
