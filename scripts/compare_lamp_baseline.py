"""One fresh, ordered pre-write check against the same turn's authenticated room sample."""

from lamp_score_receipt import bind_observation, verify_lamp_baseline, verify_named

__all__ = ["bind_observation", "final_read", "read_baseline"]


def read_baseline(field, key_file, context, advice, signed):
    """Verify the binding again inside the field executor before any reservation."""
    body = verify_lamp_baseline(key_file, context, advice, signed)
    return field.LampState(p=advice["power_before"], l=body["brightness"], ct=body["kelvin"])


def _final_read(reader, policy, native_state, *, target, advice, key_file, context, active, claim):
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
            self.target_nodes = [node for node in nodes if node.get("id") == node_id]
            return self.target_nodes

    prepared = claim(reader) if claim is not None else None
    if prepared is None:
        end = time.monotonic() + reader.timeout
        connection = socket.create_connection((reader.host, reader.port), timeout=reader.timeout)
    else:
        connection, end = prepared
    with connection:
        stream = _FinalLampCheck(connection, end, 0, preconnected=prepared is not None)
        live = NamedStream()
        result = native_state(live, policy)
        if stream.step != 2 or not active():
            raise ValueError("Incomplete lamp verification")
        return result, live.target_nodes


def final_read(reader, policy, native_state, *, target, advice, key_file, context, active, signed=None,
               with_nodes=False, claim=None):
    from absolute_lamp import FinalObservationRejected

    from ldm.contracts import DomainError

    try:
        state, nodes = _final_read(reader, policy, native_state, target=target, advice=advice, key_file=key_file,
                                   context=context, active=active, claim=claim)
        # A replay needs only live identity. A new write must still be within
        # the original observation window when the gateway finishes replying.
        if signed is not None:
            verify_lamp_baseline(key_file, context, advice, signed)
        return (state, nodes) if with_nodes else state
    except (ValueError, OSError, DomainError) as exc:
        raise FinalObservationRejected("Lamp observation failed before dispatch") from exc
