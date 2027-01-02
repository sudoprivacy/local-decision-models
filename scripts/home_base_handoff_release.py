"""Seal and serve a paired handoff reviewer over one verified mixed-room kit.

Like the parent, this worker accepts only text over its same-user local socket.
It cannot dispatch actions, contact a teacher, or schedule a task.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import home_base_handoff_fit as fit
import home_base_mixed_release as mixed
import torch
from home_base_pack import _write
from home_base_prepare import encoded, private_path, sha

VERSION = "home.room.handoff-release.v1"
_MARKER = "handoff.json"
_WIDTH = 4096
_api = mixed.reviewed.named.service


def _sources():
    modules = (
        fit,
        fit.frequency,
        fit.frequency.features,
        fit.pairs,
        fit.pairs.scope,
        fit.pack,
        fit.ridge,
    )
    sources = {m.__name__: sha(Path(m.__file__).read_bytes()) for m in modules}
    sources["home_base_handoff_release"] = sha(Path(__file__).read_bytes())
    return sources


def _filename(arm):
    return arm + ".private.safetensors"


def _manifest(parent, training, pins):
    key = fit.release_key(parent, training, pins)
    return encoded(
        dict(
            version=VERSION,
            mode="advice",
            parent=parent,
            training=training,
            width=_WIDTH,
            weights={arm: pins[arm] for arm in fit.ARMS},
            pair=key,
            sources=_sources(),
        )
    )


def _heads(folder, parent, training, pins):
    key = fit.release_key(parent, training, pins)
    heads = fit.restore(folder, key, parent=parent, training=training, pins=pins)
    if any(model.weight.numel() != _WIDTH for model in heads.values()):
        raise ValueError("wrong_handoff_width")
    return heads


def seal(model, release, directory, parent, *, checkpoints, training, pins, output):
    """Publish the manifest last. Never replace a previous or partial release."""
    mixed.base._new(output, model, release, directory, checkpoints)
    marker = _manifest(parent, training, pins)
    mixed.prepare(model, release, directory, parent)
    _heads(private_path(checkpoints), parent, training, pins)
    output.mkdir(mode=0o700)
    for arm in fit.ARMS:
        name = _filename(arm)
        _write(output / name, mixed._read(checkpoints / name, pins[arm], limit=200_000))
    _heads(output, parent, training, pins)
    _write(output / _MARKER, marker)
    return sha(marker)


def prepare(model, release, directory, handoff, digest):
    expected = {_MARKER, *(_filename(arm) for arm in fit.ARMS)}
    if (
        private_path(handoff).is_symlink()
        or not handoff.is_dir()
        or {p.name for p in handoff.iterdir()} != expected
    ):
        raise ValueError("invalid_handoff_directory")
    raw = mixed._read(handoff / _MARKER, mixed._pin(digest), limit=16384)
    doc = json.loads(raw, object_pairs_hook=_api.wire._unique)
    if type(doc) is not dict or not {"parent", "training", "weights"} <= doc.keys():
        raise ValueError("invalid_handoff_manifest")
    parent, training, pins = doc["parent"], doc["training"], doc["weights"]
    if raw != _manifest(parent, training, pins):
        raise ValueError("wrong_handoff_manifest")
    heads = _heads(handoff, parent, training, pins)
    receipt, build = mixed.prepare(model, release, directory, parent)

    def factory(score, head):
        def read(x):
            (opinions,) = fit.margins(heads, x, parent=parent, training=training)
            return opinions

        return _local_handoffs(fit.wrap(build, score, head, read, release=digest), digest)

    return receipt, factory


def _local_handoffs(propose, release):
    """The local teacher shares the same one-room boundary as reads and writes."""
    from ldm import home_base as home
    from ldm.home_base_scope import target_conflict

    def request(source, record):
        plan, batches, scopes = propose(source, record)
        _api._advice(plan)
        if plan["route"] == "mentor":
            room = fit.from_snapshot(
                record["room"],
                record["snapshot"],
                registered_scenes=tuple(record.get("registered_scenes", ())),
            )
            # Run only the existing room-name check. No device or channel is
            # inferred. The inventory sentinel never becomes a proposed action.
            reason = target_conflict(
                room, record["text"], home.Decision("inventory"), tuple(source["registered_rooms"])
            )
            if reason:
                bound = sha(encoded([VERSION, release, source, record, plan, reason]))
                plan = dict(plan, route="stop", abstained=reason, request_binding=bound)
                _api._advice(plan)
        return plan, batches, scopes

    return request


def load(model, release, directory, handoff, digest):
    receipt, factory = prepare(model, release, directory, handoff, digest)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    from swift.model.decision_head import get_scoring_head, maybe_load_trained_scoring_head

    replay = mixed.reviewed.named.update.contact.base.replay
    adapter = release / "room" / "request" / "planner" / "core" / "adapter"
    replay.checked_adapter(adapter, receipt)
    engine = replay.load_engine(model, adapter)
    if not maybe_load_trained_scoring_head(engine.model, str(adapter)):
        raise RuntimeError("missing_trained_scoring_head")
    head = get_scoring_head(engine.model)
    if head is None:
        raise RuntimeError("missing_trained_scoring_head")
    engine.max_batch_size = 4
    engine.template.truncation_strategy = "raise"
    replay.checked_adapter(adapter, receipt)

    def score(rows):
        responses, elapsed = replay.score_option_rows(engine, rows)
        return [replay.option_probabilities(response) for response in responses], round(elapsed)

    return factory(score, head)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "serve"))
    for key in ("model", "release", "mixed", "handoff"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--catalog-sha256")
    parser.add_argument("--seconds", type=int)
    parser.add_argument("--requests", type=int)
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    try:
        bundle = (args.model, args.release, args.mixed, args.handoff, args.digest)
        if args.mode == "verify":
            prepare(*bundle)
            print(json.dumps(dict(verified=True, version=VERSION, digest=args.digest)))
            return
        if (
            not args.directory
            or not args.catalog
            or not args.catalog_sha256
            or not 1 <= (args.seconds or 0) <= 86400
            or not 1 <= (args.requests or 0) <= 10000
        ):
            raise ValueError("bounded_local_session_required")
        named = mixed.reviewed.named
        key = _api.session_key(args.digest, args.catalog_sha256, **named._FLAGS)
        _api.wire.check_owner(args.directory, directory=True)
        _api._registered_names(_api.catalog(args.catalog, args.catalog_sha256))
        handle = _api.handler(
            key, args.catalog, args.catalog_sha256, load(*bundle), registered_names=True, lamp_sets=True
        )
        named.worker.listen(args.directory, key, handle, seconds=args.seconds, requests=args.requests)
    except Exception:
        parser.error("Cannot verify or serve this offline handoff package.")


if __name__ == "__main__":
    main()
