"""Read-only DGX adapter for operator-supplied lamp observations."""

from datetime import datetime, timezone


def observed_room(packet, template, names):
    if type(packet) is not dict or set(packet) != {"text", "observed_at", "lamps"}:
        raise ValueError("invalid_frame")
    lamps = packet["lamps"]
    stamp = packet["observed_at"]
    if type(lamps) is not dict or lamps.keys() != names.keys() or type(stamp) is not str:
        raise ValueError("incomplete_frame")
    instant = datetime.fromisoformat(stamp)
    if instant.tzinfo is None or not -1 <= (datetime.now(timezone.utc) - instant).total_seconds() <= 15:
        raise ValueError("old_frame")
    room = template(packet["text"])
    room["observed_at"] = stamp
    if [d["display_name"] for d in room["devices"]] != list(names):
        raise ValueError("wrong_inventory")
    for device in room["devices"]:
        name = device["display_name"]
        state = lamps[name]
        if device["label"] != names[name] or type(state) is not list or len(state) != 3:
            raise ValueError("invalid_device")
        power, level, kelvin = state
        if (
            type(power) is not bool
            or type(level) is not int
            or not 1 <= level <= 100
            or type(kelvin) is not int
            or not 1000 <= kelvin <= 10000
        ):
            raise ValueError("invalid_state")
        device["state"] = dict(power=power, brightness_percent=level, color_temperature_kelvin=kelvin)
    return room


def observed_runner(decide, template, names):
    """Keep the catalog and empty history fixed. Replace every lamp's state."""

    def run_frame(packet):
        room = observed_room(packet, template, names)
        return decide(packet["text"], room_factory=lambda _: room)

    return run_frame
