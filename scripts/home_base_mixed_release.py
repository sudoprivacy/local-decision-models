"""Seal, verify and serve an offline mixed-device room preview.

Keep the verified room release read-only. A separate, small directory contains
five extra checkpoints and one final manifest. Both directories are required.
No response can dispatch an action or create a scheduled task.
"""

import argparse
import json
import os
from pathlib import Path

import home_base_mixed_contact as contact
import home_base_mixed_review as direction
import home_base_mixed_scope as scope
import home_base_room_rebuild as base
import torch
from home_base_pack import _write
from home_base_prepare import encoded, private_path, sha

VERSION = "home.room.mixed-release.v1"
_SOURCES = (
    "mixed_release",
    "mixed_contact",
    "mixed_review",
    "mixed_scope",
    "mixed_window",
    "room_rebuild",
    "contrast_preview",
    "effect_pair",
    "effect_guard",
    "target_spans",
)
_KEYS = ("scope0", "scope2", "window", "direction0", "direction1")
_MARKER = "mixed.json"
reviewed = scope.reviewed
_read, _pin = reviewed._read, reviewed._pin
Checkpoint = direction.effects.Checkpoint


def _sources():
    folder = Path(__file__).parent
    return {name: sha((folder / f"home_base_{name}.py").read_bytes()) for name in _SOURCES}


def _file(key):
    return key + ".safetensors"


def _load(model, release, directory, parent, weights, specs):
    if private_path(release).is_symlink():
        raise ValueError("invalid_room_release")
    info = base._json(release / "release.json", parent)
    if (
        set(info) != {"version", "mode", "source", "room", "reviews", "device_commands"}
        or info["version"] != base.VERSION
        or info["mode"] != "advice"
        or type(info["device_commands"]) is not int
        or info["device_commands"] != 0
    ):
        raise ValueError("invalid_room_release")
    _pin(info["source"])
    room = release / "room"
    if room.is_symlink():
        raise ValueError("invalid_room_release")
    _read(room / "room.json", _pin(info["room"]), limit=1024 * 1024)
    if type(weights) is not dict or weights.keys() != set(_KEYS) or len(set(weights.values())) != len(_KEYS):
        raise ValueError("invalid_mixed_weights")
    if type(specs) is not list or len(specs) != 2:
        raise ValueError("invalid_direction_models")
    checks = []
    for i, spec in enumerate(specs):
        if type(spec) is not dict or set(spec) != {"design", "chars"} or type(spec["chars"]) is not list:
            raise ValueError("invalid_direction_spec")
        k = _KEYS[i + 3]
        checks.append(
            Checkpoint(directory / _file(k), _pin(weights[k]), _pin(spec["design"]), tuple(spec["chars"]))
        )
    pairs = tuple((_read(directory / _file(k), _pin(weights[k])), weights[k]) for k in _KEYS[:3])
    training, build, key = scope.prepare(
        model, room, release / "reviews", _pin(info["reviews"]), pairs[:2], window=pairs[2]
    )
    bound, vote = direction.bind(key, tuple(checks))
    variant = contact.variant(bound, info["room"], typed=False, capabilities=True)

    def factory(score):
        return contact.wrap(build, score, vote, kit=bound, parent=info["room"], capabilities=True)

    marker = encoded(
        dict(
            version=VERSION,
            parent=parent,
            weights={k: weights[k] for k in _KEYS},
            checks=specs,
            variant=variant,
            sources=_sources(),
        )
    )
    return training, factory, marker


def seal(model, release, parent, *, scopes, window, checks, output):
    """Copy only the independently pinned inputs, then load them before sealing."""
    base._new(output, model, release)
    if (
        type(scopes) is not tuple
        or len(scopes) != 2
        or type(checks) is not tuple
        or len(checks) != 2
        or any(type(c) is not Checkpoint for c in checks)
    ):
        raise ValueError("missing_mixed_review")
    items = (*scopes, window, *((c.path, c.digest) for c in checks))
    weights = {k: _pin(d) for k, (_, d) in zip(_KEYS, items, strict=True)}
    specs = [dict(design=c.design, chars=list(c.chars)) for c in checks]
    output.mkdir(mode=0o700)
    for k, (path, digest) in zip(_KEYS, items, strict=True):
        _write(output / _file(k), _read(path, digest))
    _, _, marker = _load(model, release, output, parent, weights, specs)
    _write(output / _MARKER, marker)
    return sha(marker)


def prepare(model, release, directory, digest):
    expected = {_MARKER, *(_file(k) for k in _KEYS)}
    if (
        private_path(directory).is_symlink()
        or not directory.is_dir()
        or {p.name for p in directory.iterdir()} != expected
    ):
        raise ValueError("invalid_mixed_directory")
    raw = _read(directory / _MARKER, _pin(digest), limit=262144)
    doc = json.loads(raw, object_pairs_hook=reviewed.named.service.wire._unique)
    if type(doc) is not dict or doc.get("version") != VERSION or doc.get("sources") != _sources():
        raise ValueError("wrong_mixed_runtime")
    training, factory, marker = _load(model, release, directory, doc["parent"], doc["weights"], doc["checks"])
    if marker != raw:
        raise ValueError("wrong_mixed_manifest")
    return training, factory


def load(model, release, directory, digest):
    training, factory = prepare(model, release, directory, digest)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    score = reviewed.named.update.contact.base.replay.runtime(
        model, release / "room" / "request" / "planner" / "core" / "adapter", training
    )
    return factory(score)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "serve"))
    for key in ("model", "release", "mixed"):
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
        bundle = (args.model, args.release, args.mixed, args.digest)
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
        named = reviewed.named
        api = named.service
        key = api.session_key(args.digest, args.catalog_sha256, **named._FLAGS)
        api.wire.check_owner(args.directory, directory=True)
        api._registered_names(api.catalog(args.catalog, args.catalog_sha256))
        handle = api.handler(
            key, args.catalog, args.catalog_sha256, load(*bundle), registered_names=True, lamp_sets=True
        )
        named.worker.listen(args.directory, key, handle, seconds=args.seconds, requests=args.requests)
    except Exception:
        parser.error("Cannot verify or serve this offline mixed room package.")


if __name__ == "__main__":
    main()
