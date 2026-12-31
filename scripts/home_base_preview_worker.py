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
    listen(directory, kit, lambda conn: handle(conn, kit, room, propose), seconds=seconds, requests=requests)


def listen(directory, key, on_connection, *, seconds, requests):
    """Share the owner-only transport, never the preview's two-lamp request schema."""
    wire.validate(wire.packet("test", key), key)
    if not 1 <= seconds <= 86400 or not 1 <= requests <= 10000:
        raise ValueError("bounded_trial_required")
    wire.check_owner(directory, directory=True)
    path = directory / (key[:24] + ".sock")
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
                        on_connection(conn)
                    except (ValueError, TypeError, KeyError, OSError, RecursionError):
                        # No retry, no echo or logging of the private input.
                        continue
        finally:
            if path.exists() and os.path.samestat(bound, path.lstat()):
                path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "directory"):
        parser.add_argument("--" + name, type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--kit", type=Path)
    source.add_argument("--bundle", type=Path)
    parser.add_argument("--time-review", action="store_true")
    parser.add_argument("--digest", required=True)
    parser.add_argument("--referee", type=Path)
    parser.add_argument("--referee-sha256")
    parser.add_argument("--seconds", required=True, type=int)
    parser.add_argument("--requests", required=True, type=int)
    args = parser.parse_args()
    if (args.referee is None) != (args.referee_sha256 is None):
        parser.error("--referee and --referee-sha256 must be supplied together")
    if args.bundle is not None and args.referee is not None:
        parser.error("a planner bundle already contains its reviewers")
    if args.time_review and args.bundle is None:
        parser.error("--time-review requires --bundle")
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    import torch

    torch.set_num_threads(1)
    if args.bundle is not None:
        import home_base_bundle as bundle
        import home_base_channel_pair as pair

        timing_score = None
        if args.time_review:
            key = pair.timing_identity(args.digest)
            submit, timing_score = pair.timed_planner(args.model, args.bundle, args.digest)
        else:
            key = pair.bundle_identity(args.digest)
            submit = bundle.load(args.model, args.bundle, args.digest)
        room = pair.ROOM

        def propose(text, names):
            return pair.propose_bundle(text, names, submit, timing_score=timing_score)

    elif args.referee is not None:
        import home_base_channel_pair as pair

        key = pair.identity(args.digest, args.referee_sha256)
        submit = pair.channel.load(
            args.model, args.kit, args.digest, referee=args.referee, referee_sha256=args.referee_sha256
        )
        room = pair.ROOM

        def propose(text, names):
            return pair.propose(text, names, submit)

    else:
        import home_base_counted_preview as adapter

        key = args.digest
        submit = adapter.load_student(args.model, args.kit, key, level_counts=True)
        room = adapter.ROOM

        def propose(text, names):
            return adapter.propose(text, names, submit, level_counts=True)

    serve(
        args.directory,
        key,
        room,
        propose,
        seconds=args.seconds,
        requests=args.requests,
    )


if __name__ == "__main__":
    main()
