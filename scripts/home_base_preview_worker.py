"""Bounded local 9B worker for the synthetic office preview. Linux AF_UNIX only."""

from __future__ import annotations

import argparse
import os
import socket
import time
from pathlib import Path

import home_base_preview_wire as wire


def handle(conn, kit, room, propose):
    wire.check_peer(conn)
    conn.settimeout(2)
    request = wire.receive(conn)
    wire.validate(request, kit)
    text = request["text"]
    names = wire.room_pair(room, text)
    goals = propose(text, names)
    wire.send(conn, dict(schema=wire.SCHEMA, binding=wire.digest(request), goals=goals))


def serve(directory, kit, room, propose, *, seconds, requests):
    wire.validate(wire.packet("test", kit), kit)
    if not 1 <= seconds <= 86400 or not 1 <= requests <= 10000:
        raise ValueError("bounded_trial_required")
    wire.check_owner(directory, directory=True)
    path = directory / (kit[:24] + ".sock")
    deadline = time.monotonic() + seconds
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind(str(path))
        bound = path.lstat()
        try:
            wire.check_owner(path)
            server.listen(1)
            print("ready", flush=True)
            for _ in range(requests):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                server.settimeout(remaining)
                try:
                    conn, _ = server.accept()
                except TimeoutError:
                    break
                with conn:
                    try:
                        handle(conn, kit, room, propose)
                    except (ValueError, TypeError, KeyError, OSError, RecursionError):
                        # No retry, no echo or logging of the private input.
                        continue
        finally:
            if path.exists() and os.path.samestat(bound, path.lstat()):
                path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "kit", "directory"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--seconds", required=True, type=int)
    parser.add_argument("--requests", required=True, type=int)
    args = parser.parse_args()
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    import home_base_counted_preview as adapter
    import torch

    torch.set_num_threads(1)
    submit = adapter.load_student(args.model, args.kit, args.digest, level_counts=True)
    serve(
        args.directory,
        args.digest,
        adapter.ROOM,
        lambda text, names: adapter.propose(text, names, submit, level_counts=True),
        seconds=args.seconds,
        requests=args.requests,
    )


if __name__ == "__main__":
    main()
