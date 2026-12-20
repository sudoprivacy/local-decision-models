"""Paired LAN timing for a currently verified, enrolled, read-only lamp.

Run only inside the private diagnostic process with an authenticated reader.
No discovery, write, policy change, connection pool or web endpoint here.
Only elapsed times leave the process. Revalidate the binding before each trial.
"""

import json
import socket
import time
from contextlib import ExitStack
from itertools import permutations

MODES = ("separate", "reuse", "overlap")


def _connect(reader, deadline):
    started = time.monotonic()
    remaining = deadline - started
    if remaining <= 0:
        raise TimeoutError("no read time remaining")
    conn = socket.create_connection((reader.host, reader.port), timeout=remaining)
    return conn, time.monotonic() - started


def _ms(duration):
    return round(duration * 1000, 3)


def _verify_tail(raw):
    """Only complete property notices may trail a reply on a closing socket."""
    if raw and not raw.endswith(b"\r\n"):
        raise ValueError("truncated frame on topology stream")
    for line in raw.split(b"\r\n"):
        if line:
            msg = json.loads(line)
            if (not isinstance(msg, dict) or msg.get("method") != "gateway_post.prop"
                    or "error" in msg or msg.get("result") not in (None, "ok")):
                raise ValueError("unexpected frame on topology stream")


def _observe(reader, node_id, validate, check_class, mode, pool):
    if type(node_id) is not int or node_id <= 0 or mode not in MODES:
        raise ValueError("expected a registered node and read mode")
    start = time.monotonic()
    deadline = start + reader.timeout
    with ExitStack() as opened:
        def connect():
            conn, elapsed = _connect(reader, deadline)
            opened.callback(conn.close)
            return conn, elapsed

        # Speculate only on a TCP handshake to the already verified address.
        # No second request until the registered topology has been checked.
        pending = pool.submit(_connect, reader, deadline) if mode == "overlap" else None
        speculative = None
        try:
            conn, setup = connect()
            check = check_class(conn, deadline, node_id)
            topology = check.query("gateway_get.topology")
            row = validate(topology)
            if type(row) is not int or row != node_id:
                raise ValueError("topology mismatch")
            split = time.monotonic()
        finally:
            if pending is not None:
                speculative, second = pending.result()
                opened.callback(speculative.close)
        if mode != "reuse":
            _verify_tail(check.buffered)
            check.buffered = b""
            conn.close()
            if mode == "separate":
                speculative, second = connect()
            check.connection = speculative
        else:
            second = 0.0
        node_start = time.monotonic()
        nodes = check.query("gateway_get.node", node_id)
        stop = time.monotonic()
        if check.step != 2 or stop > deadline:
            raise ValueError("incomplete or late reading")
    return nodes, dict(total=_ms(stop - start), connect=_ms(setup), topology=_ms(split - start - setup),
                       second_connect=_ms(second), between=_ms(node_start - split), node=_ms(stop - node_start))


def compare(get_reader, validate, node_id, check_class, *, cycles=2, pause=0.35):
    """Balance all six orders. Refuse comparisons across different devices or states.

    get_reader must check the current registration and yield one approved reader.
    validate receives the topology and must return the unique enrolled node ID.
    """
    from concurrent.futures import ThreadPoolExecutor

    if type(cycles) is not int or not 1 <= cycles <= 3 or not 0.25 <= pause <= 2:
        raise ValueError("invalid diagnostic budget")
    result = []
    baseline = None
    with ThreadPoolExecutor(max_workers=1) as pool:
        for order in list(permutations(MODES)) * cycles:
            pair = {}
            for mode in order:
                reader = get_reader()
                rows, timing = _observe(reader, node_id, validate, check_class, mode, pool)
                if (len(rows) != 1 or type(rows[0].get("id")) is not int or rows[0]["id"] != node_id
                        or rows[0].get("pt") != 3 or rows[0].get("nt", 2) != 2 or rows[0].get("o") is not True):
                    raise ValueError("unverified lamp")
                status = rows[0]["params"]
                state = (reader.host, reader.port, rows[0]["n"], status["p"], status["l"], status["ct"])
                if type(state[3]) is not bool or type(state[4]) is not int or type(state[5]) is not int:
                    raise ValueError("unverified reading")
                if baseline is None:
                    baseline = state
                if state != baseline:
                    raise ValueError("lamp or gateway changed")
                pair[mode] = timing
                time.sleep(pause)
            result.append(pair)
    return result
