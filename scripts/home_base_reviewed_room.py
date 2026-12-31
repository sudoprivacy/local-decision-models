"""Pinned, advice-only room worker with named-light and scope review updates.

The release directory has fixed, local filenames. No input may select a file,
a different catalog, a tool, a training target or an execution credential.
"""

import argparse
import json
import os
from pathlib import Path

import home_base_both_scope as both
import home_base_named_room as named
import home_base_revision_panel as revision
import torch
from home_base_prepare import encoded, private_path, sha

VERSION = "home.offline.reviewed-room.v1"
SOURCES = (
    "reviewed_room",
    "both_scope",
    "pair_review",
    "revision_panel",
    "purpose_panel",
    "request_purpose",
    "release_audit",
    "role_numbers",
    "final_effects",
)
PARTS = ("scope", "flat", "effects", "roles0", "roles1", "dual0", "dual1", "dual2")
_pin = named.update.kit.amounts.kit.edits._pin
_read = named.update._read


def manifest(recipe, digests, purposes):
    """Canonical manifest from separately attested digests, never inferred paths."""
    if type(digests) is not dict or set(digests) != set(PARTS):
        raise ValueError("invalid_review_parts")
    if type(purposes) is not list or len(purposes) != 3:
        raise ValueError("invalid_review_purposes")
    checked = []
    for spec in purposes:
        if (
            type(spec) is not dict
            or set(spec) != {"digest", "design", "chars"}
            or type(spec["chars"]) is not list
        ):
            raise ValueError("invalid_review_classifier")
        named.spans._metadata(spec["design"], tuple(spec["chars"]))
        checked.append(dict(digest=_pin(spec["digest"]), design=spec["design"], chars=spec["chars"]))
    files = {name: _pin(digests[name]) for name in PARTS}
    if len(set(files.values()) | {v["digest"] for v in checked}) != len(PARTS) + len(checked):
        raise ValueError("reused_review_weights")
    root = Path(__file__).parent
    sources = {key: sha((root / f"home_base_{key}.py").read_bytes()) for key in SOURCES}
    return encoded(dict(version=VERSION, recipe=_pin(recipe), parts=files, purposes=checked, sources=sources))


def _read_manifest(directory, pin):
    if private_path(directory).is_symlink() or not directory.is_dir():
        raise ValueError("invalid_review_directory")
    raw = _read(directory / "reviews.json", _pin(pin), limit=262144)
    doc = json.loads(raw, object_pairs_hook=named.service.wire._unique)
    if type(doc) is not dict or set(doc) != {"version", "recipe", "parts", "purposes", "sources"}:
        raise ValueError("invalid_review_manifest")
    if raw != manifest(doc["recipe"], doc["parts"], doc["purposes"]):
        raise ValueError("wrong_review_runtime")
    return doc


def _individual(directory, doc, head, prepared):
    _, _, select, opts, edits, purpose, guard = prepared

    def part(name):
        expected = doc["parts"][name]
        return _read(directory / (name + ".safetensors"), expected), expected

    checks = tuple(
        revision.purpose.Checkpoint(
            directory / f"purpose{i}.safetensors", spec["digest"], spec["design"], tuple(spec["chars"])
        )
        for i, spec in enumerate(doc["purposes"])
    )
    parent, choose = both.bind(doc["recipe"], select, opts, tuple(part(f"dual{i}") for i in range(3)))
    return revision.experiment(
        parent,
        choose,
        opts,
        edits,
        purpose,
        guard,
        head,
        scope=part("scope"),
        effects=part("flat"),
        revision_effects=part("effects"),
        reviewers=(part("roles0"), part("roles1")),
        checks=checks,
        guard_target=True,
    )


def prepare(model, root, directory, pin):
    """Validate the whole parent chain and all updates before loading the 9B."""
    doc = _read_manifest(directory, pin)
    update, head = named._restore(directory / "recipe.json", doc["recipe"], directory / "address.safetensors")
    prepared = named.update._prepare(model, root, update, directory / "update.safetensors")
    parent, training, _, opts, edits, purpose, guard = prepared
    _, single = _individual(directory, doc, head, prepared)

    def group(call):
        return named.update.kit._reviewer(parent, call, opts, edits, purpose, guard)

    def build(score):
        return named.update.groups.build(group, score, room_options=True, individual_factory=single)

    return training, build


def load(model, root, directory, pin):
    training, build = prepare(model, root, directory, pin)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    score = named.update.contact.base.replay.runtime(
        model, root / "request" / "planner" / "core" / "adapter", training
    )
    return build(score)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "serve"))
    for key in ("model", "bundle", "reviews"):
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
        if args.mode == "verify":
            prepare(args.model, args.bundle, args.reviews, args.digest)
            print(json.dumps(dict(verified=True, version=VERSION, digest=args.digest)))
            return
        if (
            not args.directory
            or not args.catalog
            or not args.catalog_sha256
            or args.seconds is None
            or not 1 <= args.seconds <= 86400
            or args.requests is None
            or not 1 <= args.requests <= 10000
        ):
            raise ValueError("bounded_local_session_required")
        api = named.service
        key = api.session_key(args.digest, args.catalog_sha256, **named._FLAGS)
        api.wire.check_owner(args.directory, directory=True)
        api._registered_names(api.catalog(args.catalog, args.catalog_sha256))
        plan = load(args.model, args.bundle, args.reviews, args.digest)
        handle = api.handler(
            key, args.catalog, args.catalog_sha256, plan, registered_names=True, lamp_sets=True
        )
        named.worker.listen(args.directory, key, handle, seconds=args.seconds, requests=args.requests)
    except Exception:
        parser.error("Cannot verify or serve this local room package.")


if __name__ == "__main__":
    main()
