"""Convert the existing Pro LAN profile or verified room read into a decision catalog.

The model gets only one logical room. Bindings, gateway credentials, raw readings
and decisions about writes remain at the existing site authority.
"""

from .home_base import VERSION, Decision, Device, Room, digest, infer
from .home_base_scope import target_conflict

_PRODUCT = {3: "lamp", 6: "curtain", 7: "relay", 13: "panel", 138: "sensor"}


def _device(name, product, state):
    if type(product) is not int or product not in _PRODUCT or type(state) is not dict:
        raise ValueError("unsupported_room_device")
    channels = ()
    if product in (7, 13):
        seen = state.get("channel_power")
        if (
            type(seen) is not dict
            or not seen
            or any(type(n) is not str or n not in ("1", "2", "3", "4", "5", "6") for n in seen)
            or any(v is not None and type(v) is not bool for v in seen.values())
        ):
            raise ValueError("invalid_channel_map")
        channels = tuple(sorted(map(int, seen)))
    return Device(name, _PRODUCT[product], channels)


def _catalog(name, devices, registered_scenes):
    if type(registered_scenes) is not tuple:
        raise ValueError("expected_local_scene_registry")
    return Room(name, tuple(devices) + tuple(Device(scene, "scene") for scene in registered_scenes))


def from_profile(profile, topology, room_id, *, registered_scenes=()):
    """Use the exact private discovery output. Never infer membership or scene effects from names."""
    # Only profile discovery needs the full site setup dependencies. A sealed
    # snapshot client also runs in the standard-library-only model host.
    from .home_setup import room_setup

    if (
        type(room_id) is not int
        or room_id <= 0
        or type(profile) is not dict
        or profile.get("source") != "yeelight_pro_lan_v2_22_inventory"
    ):
        raise ValueError("unverified_room")
    setup = room_setup(profile, topology, {})
    # An incomplete inventory could turn 'all lamps' into a partial plan.
    if setup["needs_review"]:
        raise ValueError("incomplete_inventory")
    (room,) = (
        row
        for row in profile["collections"]["rooms"] or []
        if row["ref"] == f"{profile['connection_id']}/1/{room_id}"
    )
    (group,) = (r for r in setup["rooms"] if r["room_id"] == room_id and r["within_site_limit"])
    nodes = {row["ref"]: row for row in profile["collections"]["nodes"]}
    devices = []
    for spec in group["read_nodes"]:
        node = nodes[f"{profile['connection_id']}/2/{spec['node_id']}"]
        devices.append(_device(node["name"], node["product_type"], node["state"]))
    return _catalog(room["name"], devices, registered_scenes)


def from_snapshot(name, snapshot, *, registered_scenes=()):
    """Adapt a single room returned by the existing authenticated observation reader."""
    if type(snapshot) is not dict or type(snapshot.get("devices")) is not list or not snapshot["devices"]:
        raise ValueError("invalid_room_snapshot")
    labels = set()
    devices = []
    for row in snapshot["devices"]:
        if (
            type(row) is not dict
            or type(row.get("label")) is not str
            or not row["label"].strip()
            or row["label"] in labels
        ):
            raise ValueError("invalid_device_label")
        labels.add(row["label"])
        devices.append(
            _device(row.get("display_name") or row["label"], row.get("product_type"), row.get("state"))
        )
    return _catalog(name, devices, registered_scenes)


def _step(name, choice):
    op, sep, arg = choice.partition(":")
    fields = {"device": name, "operation": op}
    if sep:
        fields["channel" if op in ("close", "open") else "value"] = int(arg)
    return fields


def advise_profile(profile, topology, room_id, text, score_rows, *, registered_scenes=()):
    """Keep other room names on the site, outside the model request."""
    room = from_profile(profile, topology, room_id, registered_scenes=registered_scenes)
    names = tuple(row["name"] for row in profile["collections"]["rooms"])
    return advise(room, text, score_rows, registered_rooms=names)


def advise(room, text, score_rows, *, registered_rooms=()):
    """No write credentials or dispatch callback. 'write' means requested intent only."""
    result, cost = infer(room, text, score_rows)
    return _proposal(room, text, result, cost, registered_rooms, VERSION, digest(room, text))


def _proposal(room, text, result, cost, registered_rooms, schema, binding, *, paired_channels=False):
    """Apply the same local room/channel checks to every offline vocabulary."""
    reason = target_conflict(room, text, result, registered_rooms, paired_channels=paired_channels)
    if reason:
        result = Decision("stop")
    return dict(
        schema=schema,
        mode="advice",
        executed=False,
        request_binding=binding,
        route=result.route,
        steps=[_step(*step) for step in result.steps],
        preserve=list(result.preserve),
        inference_ms=cost,
        **({"abstained": reason} if reason else {}),
    )
