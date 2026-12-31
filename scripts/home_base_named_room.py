"""Optional local room preview with one registered lamp name and a separate address check.

The existing service, its older packages and its client schema stay unchanged.
The only exposed result is advice. No external model or gateway is configured.
"""

import argparse
import json
import os
from pathlib import Path

import home_base_address_review as address
import home_base_name_context as names
import home_base_preview_worker as worker
import home_base_room_service as service
import home_base_room_update as update
import home_base_span_replay as spans
import torch
from home_base_prepare import encoded, sha

from ldm import home_base as home

VERSION = "home.room.named-lamp.v1"
_SOURCES = ("named_room", "name_context", "address_review", "room_spans", "target_spans", "span_replay")
_FLAGS = dict(registered_names=True, lamp_sets=True, room_options=True)


def manifest(parent, *, ckpt, design, chars):
    """Serialize the local review recipe. No request history or device addresses."""
    service.session_key(parent, ckpt)
    spans._metadata(design, tuple(chars))
    if type(chars) not in (list, tuple) or address.rooms.MARKER not in chars:
        raise ValueError("missing_room_vocabulary")
    root = Path(__file__).parent
    sources = {key: sha((root / f"home_base_{key}.py").read_bytes()) for key in _SOURCES}
    return encoded(
        dict(version=VERSION, parent=parent, ckpt=ckpt, design=design, chars=chars, sources=sources)
    )


def _restore(recipe, pin, weights):
    raw = update._read(recipe, update.kit.amounts.kit.edits._pin(pin), limit=131072)
    info = json.loads(raw, object_pairs_hook=service.wire._unique)
    if type(info) is not dict or set(info) != {"parent", "design", "ckpt", "chars", "version", "sources"}:
        raise ValueError("invalid_named_room_recipe")
    args = {key: info[key] for key in ("parent", "ckpt", "design", "chars")}
    if manifest(**args) != raw:
        raise ValueError("wrong_named_room_runtime")
    model = spans.restore(weights, digest=info["ckpt"], design=info["design"], chars=tuple(info["chars"]))
    return info["parent"], model


def _bind(score, room, text):
    """Only the primary batch gets the fact. Leave a subsequent timing vote untouched."""
    first = True

    def contextual(rows):
        nonlocal first
        if not first:
            return score(rows)
        if rows != names.questions(room, text, arm="original"):
            raise ValueError("unexpected_lamp_questions")
        first = False
        return score(names.questions(room, text, arm="context"))

    return contextual


def _individual(pin, select, opts, edits, purpose, guard, head):
    base = update._factory(pin, select, opts, edits, purpose, guard)

    def factory(score):
        normal = base(score)

        def review(record):
            room = update.kit.amounts._input(record)
            text = record["text"]
            refs = home._reference_spans(room.devices, text)
            if len(refs) != 1 or refs[0][2].kind != "lamp" or update.kit.amounts.amounts(room, text):
                return normal(record)
            chosen = address.options(opts, head, room, text, tuple(record["registered_rooms"]))
            return update.kit._reviewer(pin, _bind(score, room, text), chosen, edits, purpose, guard)(record)

        return review

    return factory


def load(model, root, pin, recipe, weights, review_update):
    """Load every review once. Only the non-group path can request an address check."""
    revision, head = _restore(recipe, pin, weights)
    parent, training, select, opts, edits, purpose, guard = update._prepare(
        model, root, revision, review_update
    )
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    score = update.contact.base.replay.runtime(
        model, root / "request" / "planner" / "core" / "adapter", training
    )

    def group(call):
        return update.kit._reviewer(parent, call, opts, edits, purpose, guard)

    single = _individual(pin, select, opts, edits, purpose, guard, head)
    return update.groups.build(group, score, room_options=True, individual_factory=single)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "model", "bundle", "recipe", "weights", "review-update", "catalog"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("digest", "catalog-sha256"):
        parser.add_argument("--" + name, required=True)
    for name in ("seconds", "requests"):
        parser.add_argument("--" + name, required=True, type=int)
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    try:
        key = service.session_key(args.digest, args.catalog_sha256, **_FLAGS)
        service.wire.check_owner(args.directory, directory=True)
        if not 1 <= args.seconds <= 86400 or not 1 <= args.requests <= 10000:
            raise ValueError("bounded_session_required")
        service._registered_names(service.catalog(args.catalog, args.catalog_sha256))
        planner = load(args.model, args.bundle, args.digest, args.recipe, args.weights, args.review_update)
        handle = service.handler(
            key, args.catalog, args.catalog_sha256, planner, registered_names=True, lamp_sets=True
        )
        worker.listen(args.directory, key, handle, seconds=args.seconds, requests=args.requests)
    except Exception:
        parser.error("Cannot start or serve the pinned local room preview.")


if __name__ == "__main__":
    main()
