"""Bound requests for the isolated speech diagnostic. No gateway or model imports."""

from time import monotonic_ns

import home_base_preview_wire as wire

SCHEMA = "home.room.direct-speech.v1"


def key(kit, catalog, readouts):
    for pin in (kit, catalog, readouts):
        wire.validate(wire.packet("probe", pin), pin)
    return wire.digest([SCHEMA, kit, catalog, readouts])


def reviewed_key(kit, catalog, readouts, reviews):
    """Bind the joint listener to the frozen parent and the room review bundle."""
    wire.validate(wire.packet("probe", reviews), reviews)
    return wire.digest([SCHEMA, "reviewed-room", key(kit, catalog, readouts), reviews])


def lighting_key(kit, catalog, readouts, reviews, training):
    """Isolate immediate-lighting votes from general-purpose speech decisions."""
    wire.validate(wire.packet("probe", training), training)
    return wire.digest([SCHEMA, "light-intent-v1", reviewed_key(kit, catalog, readouts, reviews), training])


def sequence_key(kit, catalog, readouts, reviews, training, sequence_digest, sequence_training):
    """Give the stricter experimental socket a separate identity."""
    base = lighting_key(kit, catalog, readouts, reviews, training)
    for pin in (sequence_digest, sequence_training):
        wire.validate(wire.packet("probe", pin), pin)
    return wire.digest([SCHEMA, "sequence-review-v1", base, sequence_digest, sequence_training])


def packet(text, pin):
    data = wire.packet(text, pin)
    wire.validate(data, pin)
    if len(text) > 256:
        raise ValueError("speech_input_too_long")
    return dict(data, schema=SCHEMA)


def validate(query, pin):
    if type(query) is not dict or query.get("schema") != SCHEMA:
        raise ValueError("wrong_speech_schema")
    wire.validate(dict(query, schema=wire.SCHEMA), pin)
    if len(query["text"]) > 256:
        raise ValueError("speech_input_too_long")


def checked(query, result, pin):
    validate(query, pin)
    if (
        type(result) is not dict
        or set(result) != {"schema", "binding", "immediate", "elapsed_ms"}
        or result["schema"] != SCHEMA
        or type(result["immediate"]) is not bool
        or type(result["elapsed_ms"]) is not int
        or not 0 <= result["elapsed_ms"] <= 5000
        or result["binding"] != wire.digest([query, result["immediate"], result["elapsed_ms"]])
    ):
        raise ValueError("invalid_speech_result")
    return result["immediate"]


def handler(room_answer, speech, pin):
    """Single serial dispatcher for the isolated job. An invalid response ends the request."""
    seen = set()

    def handle(conn):
        wire.check_peer(conn)
        conn.settimeout(2)
        query = wire.receive(conn)
        if type(query) is not dict or type(query.get("id")) is not str or query["id"] in seen:
            raise ValueError("missing_or_replayed_query")
        seen.add(query["id"])
        if query.get("schema") != SCHEMA:
            wire.send(conn, room_answer(query))
            return
        validate(query, pin)
        start = monotonic_ns()
        decision = speech(query["text"])
        elapsed = round((monotonic_ns() - start) / 1e6)
        reply = dict(
            schema=SCHEMA,
            immediate=decision,
            elapsed_ms=elapsed,
            binding=wire.digest([query, decision, elapsed]),
        )
        checked(query, reply, pin)
        wire.send(conn, reply)

    return handle
