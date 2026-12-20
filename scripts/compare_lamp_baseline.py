"""Trial of a per-turn signed lamp baseline. No HTTP, CLI or deployment entry point."""

import hmac
from datetime import UTC, datetime

from lamp_score_receipt import signature, verify_named

_DOMAIN = b"residential.named-lamp.baseline.v1\0"


def _validate(body, advice):
    if not isinstance(body, dict) or set(body) != {"score", "observed_at", "brightness", "kelvin"}:
        raise ValueError("Incomplete lamp baseline")
    if (body["score"] != advice["signature"] or type(body["brightness"]) is not int
            or not 1 <= body["brightness"] <= 100 or type(body["kelvin"]) is not int
            or not 2700 <= body["kelvin"] <= 6500 or not isinstance(body["observed_at"], str)):
        raise ValueError("Invalid lamp baseline")
    when = datetime.fromisoformat(body["observed_at"])
    # Both clocks are on the office host. Reject a future sample or one
    # taken after the score. The score timestamp is truncated to seconds.
    if (when.tzinfo is None or not 0 <= (datetime.now(UTC) - when).total_seconds() <= 2
            or when.timestamp() >= advice["issued_at"] + 1):
        raise ValueError("Invalid lamp observation time")


def bind_observation(key_file, room, advice):
    """Called by the trusted scorer on its original room input, never on model output fields."""
    name = advice["lamp_name"]
    context = advice["receipt_context"]
    verify_named(key_file, advice, context, name)
    binding = room["lamp_bindings"][name]
    handle = binding.get("target_handle")
    row, = [device for device in room["devices"] if device.get("display_name") == name]
    if (row["product_type"] != 3 or row["online"] is not True or binding["bound"] is not True
            or row["state"]["power"] is not advice["power_before"]
            or advice["model_action"] != ("turn_off" if advice["power_before"] else "turn_on")
            or (handle is None and (not isinstance(context, str) or row.get("demo_lamp") is not True))
            or (handle is not None and (not isinstance(context, list) or len(context) != 2 or context[1] != handle))):
        raise ValueError("Lamp does not match the scored observation")
    body = dict(score=advice["signature"], observed_at=room["observed_at"],
                brightness=row["state"]["brightness_percent"], kelvin=row["state"]["color_temperature_kelvin"])
    _validate(body, advice)
    return body, signature(key_file, body, _DOMAIN)


def read_baseline(field, key_file, context, advice, signed):
    """Verify the binding again inside the field executor before any reservation."""
    verify_named(key_file, advice, context, advice["lamp_name"])
    body, tag = signed
    _validate(body, advice)
    if (not isinstance(tag, str) or not tag.isascii()
            or not hmac.compare_digest(signature(key_file, body, _DOMAIN), tag)):
        raise ValueError("Invalid lamp baseline signature")
    return field.LampState(p=advice["power_before"], l=body["brightness"], ct=body["kelvin"])


def _final_read(reader, policy, native_state, *, target, advice, key_file, context, active):
    """One ordered, live read. Native code checks the room before querying all node names."""
    import socket
    import time

    from site_lamp_status import named_lamp_rows

    from ldm.yeelight_room import _FinalLampCheck

    if (not active() or target["gateway_identity"] != policy.gateway_identity
            or target["node_id"] != policy.node_id or target["room_id"] != policy.room_id
            or target["product_type"] != 3):
        raise ValueError("Unverified lamp registration")

    class NamedStream:
        topology = None

        def query(self, method, node_id=None):
            if method == "gateway_get.topology" and node_id is None:
                self.topology = stream.query(method)
                return self.topology
            if method != "gateway_get.node" or node_id != policy.node_id or self.topology is None:
                raise ValueError("Unexpected lamp lookup")
            nodes = stream.query(method, 0)
            config = {**target, "read_nodes": [target]}
            lamp, = named_lamp_rows(config, self.topology, nodes)["lamps"]
            verify_named(key_file, advice, context, lamp["name"])
            if lamp["online"] is not True or lamp["bound"] is not True or not active():
                raise ValueError("Unverified live lamp")
            return [node for node in nodes if node.get("id") == node_id]

    end = time.monotonic() + reader.timeout
    with socket.create_connection((reader.host, reader.port), timeout=reader.timeout) as connection:
        stream = _FinalLampCheck(connection, end, 0)
        result = native_state(NamedStream(), policy)
        if stream.step != 2 or not active():
            raise ValueError("Incomplete lamp verification")
        return result


def final_read(reader, policy, native_state, *, target, advice, key_file, context, active, signed=None):
    from absolute_lamp import FinalObservationRejected

    from ldm.contracts import DomainError

    try:
        state = _final_read(reader, policy, native_state, target=target, advice=advice, key_file=key_file,
                            context=context, active=active)
        # A replay needs only live identity. A new write must still be within
        # the original observation window when the gateway finishes replying.
        if signed is not None:
            _validate(signed[0], advice)
        return state
    except (ValueError, OSError, DomainError) as exc:
        raise FinalObservationRejected("Lamp observation failed before dispatch") from exc
