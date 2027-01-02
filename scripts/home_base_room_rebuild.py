"""Rebuild a private advice-only room release after changing its runtime.

Use export with the original verified runtime. Pin its receipt independently,
then use build in the target checkout. The original and target runtimes never
share an import path. Neither phase loads a model server or an actuator.
"""

import argparse
import json
import os
from pathlib import Path

import home_base_reviewed_room as reviewed
import home_base_room_update as delta
import home_base_room_variant as variant
import torch
from home_base_pack import _write
from home_base_prepare import encoded, private_path, sha

VERSION = "home.room.rebuild.v1"
room, request = variant.room, variant.request
planner, edits = variant.planner, variant.edits
_read = variant._read


def _new(path, *inputs):
    if (
        private_path(path).exists()
        or path.is_symlink()
        or not path.parent.is_dir()
        or any(path.resolve().is_relative_to(p.resolve()) for p in inputs)
    ):
        raise ValueError("new_private_output_required")


def _json(path, pin):
    return json.loads(_read(private_path(path), edits._pin(pin)), object_pairs_hook=planner._unique)


def _variants(original, raw):
    """Reconstruct individual variants from a *verified* review delta."""
    base = delta.tensors(original)
    layers = delta.tensors(raw)
    layers.pop("binding")
    parts = {}
    for key, prefixes in delta._PARTS.items():
        items = {
            name: layers.pop(key + "/" + name) if name.split(".")[0] in prefixes else value
            for name, value in base.items()
        }
        body = delta.contact.base._serialize(items)
        parts[key] = (body, sha(body))
    if layers:
        raise ValueError("extra_update_layer")
    return parts


def export(model, source, reviews, *, room_pin, review_pin, output):
    """Verify the original chain. Transfer only digests, never runtime code."""
    _new(output, model, source, reviews)
    doc = reviewed._read_manifest(reviews, review_pin)
    spec = _json(reviews / "recipe.json", doc["recipe"])
    _json(source / "room.json", room_pin)
    training, _ = reviewed.prepare(model, source, reviews, review_pin)
    original = delta._original(source, room_pin)
    raw = _read(reviews / "update.safetensors", spec["parent"])
    # A valid update bound to a different room must never migrate.
    delta._selector(room_pin, original, training, raw)
    parts = _variants(original, raw)
    if delta.pack(room_pin, original, parts) != raw:
        raise ValueError("different_source_review")
    payload = encoded(
        dict(
            version=VERSION,
            room=room_pin,
            reviews=review_pin,
            parts={k: pin for k, (_, pin) in parts.items()},
        )
    )
    _write(output, payload)
    return sha(payload)


def _room(model, source, room_pin, receipt, manifest, output):
    """Run the standard builders with pinned training artifacts and frozen heads."""
    home = _json(source / "room.json", room_pin)
    old = source / "request"
    req = _json(old / "request.json", home["parent"])
    bundle = old / "planner"
    meta = _json(bundle / "bundle.json", req["planner"])
    core = bundle / "core"
    inputs = _json(core / "kit.json", meta["core"])
    previous = _json(old / "edits" / "edits.json", req["edits"])
    if (
        req["check_count"] is not True
        or previous["core"] != req["planner"]
        or planner.digest(manifest) != inputs["source_manifest"]
    ):
        raise ValueError("different_training_source")
    _read(core / "receipt.json", inputs["files"]["receipt.json"])
    inner = output / "request"
    output.mkdir(mode=0o700)
    inner.mkdir(mode=0o700)
    dest = inner / "planner"
    result = planner.build(
        model, core / "adapter", receipt, manifest, bundle / "review.safetensors", meta["reviews"], dest
    )
    base_pin = result["digest"]
    new = _json(dest / "bundle.json", base_pin)
    data = _json(dest / "core" / "kit.json", new["core"])
    for name in ("receipt.json", *("adapter/" + key for key in planner.core.FILES)):
        if data["files"][name] != inputs["files"][name]:
            raise ValueError("changed_training_artifact")
    if (new["base"], new["reviews"]) != (meta["base"], meta["reviews"]):
        raise ValueError("changed_planner_weights")
    files = {
        k: (old / "edits" / (k + ".safetensors"), v["digest"], v["design"], tuple(v["chars"]))
        for k, v in previous["heads"].items()
    }
    edit_pin = edits.pack(inner / "edits", base_pin, files)
    purpose = variant._members(old, request._MEMBERS, req["members"], request.panel.Checkpoint)
    parent = request.seal(model, inner, base_pin, edit_pin, purpose, check_count=True)
    effects = variant._members(source, room._MEMBERS, home["effects"], room.effects.Checkpoint)
    return room.seal(model, output, parent, effects)


def _reviews(source, destination, old_pin, new_pin, original, parts):
    doc = _json(source / "reviews.json", old_pin)
    recipe = _json(source / "recipe.json", doc["recipe"])
    body = _read(source / "update.safetensors", recipe["parent"])
    variants = _variants(original, body)
    if {k: v[1] for k, v in variants.items()} != parts:
        raise ValueError("different_review_inputs")
    fresh = delta.pack(new_pin, original, variants)
    _same_weights(body, fresh)
    spec = reviewed.named.manifest(sha(fresh), **{k: recipe[k] for k in ("ckpt", "design", "chars")})
    payload = reviewed.manifest(sha(spec), doc["parts"], doc["purposes"])
    destination.mkdir(mode=0o700)
    names = {"address": recipe["ckpt"], **doc["parts"]}
    names.update({f"purpose{i}": s["digest"] for i, s in enumerate(doc["purposes"])})
    for key, pin in names.items():
        name = key + ".safetensors"
        _write(destination / name, _read(source / name, pin))
    _write(destination / "update.safetensors", fresh)
    _write(destination / "recipe.json", spec)
    _write(destination / "reviews.json", payload)
    return sha(payload)


def _same_weights(old, new):
    before, after = delta.tensors(old), delta.tensors(new)
    if before.keys() != after.keys() or any(
        before[k].dtype != after[k].dtype or not torch.equal(before[k], after[k])
        for k in before
        if k != "binding"
    ):
        raise ValueError("changed_review_weights")


def build(model, source, reviews, *, receipt, manifest, transfer, pin, output):
    """Use a new directory and seal the release only after a clean reload."""
    _new(output, model, source, reviews, receipt, manifest, transfer)
    doc = _json(transfer, pin)
    if set(doc) != {"version", "room", "reviews", "parts"} or doc["version"] != VERSION:
        raise ValueError("invalid_rebuild_transfer")
    for f in (receipt, manifest):
        if private_path(f).is_symlink() or not f.is_file():
            raise ValueError("invalid_training_input")
    output.mkdir(mode=0o700)
    root = output / "room"
    directory = output / "reviews"
    new_pin = _room(model, source, doc["room"], receipt, manifest, root)
    review_pin = _reviews(
        reviews, directory, doc["reviews"], new_pin, delta._original(root, new_pin), doc["parts"]
    )
    reviewed.prepare(model, root, directory, review_pin)
    info = dict(
        version=VERSION, mode="advice", source=pin, room=new_pin, reviews=review_pin, device_commands=0
    )
    payload = encoded(info)
    _write(output / "release.json", payload)
    return dict(info, digest=sha(payload))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("export", "build"):
        cmd = sub.add_parser(mode)
        for key in ("model", "source", "reviews", "output"):
            cmd.add_argument("--" + key, type=Path, required=True)
        if mode == "export":
            cmd.add_argument("--room-pin", required=True)
            cmd.add_argument("--review-pin", required=True)
        else:
            for key in ("receipt", "manifest", "transfer"):
                cmd.add_argument("--" + key, type=Path, required=True)
            cmd.add_argument("--pin", required=True)
    args = vars(parser.parse_args())
    os.umask(0o077)
    torch.set_num_threads(1)
    if args.pop("mode") == "export":
        result = dict(version=VERSION, digest=export(**args), device_commands=0)
    else:
        result = build(**args)
    print(encoded(result).decode())


if __name__ == "__main__":
    main()
