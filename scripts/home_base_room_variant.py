"""Derive an offline kit with a single, explicitly scoped reviewer change."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import home_base_bundle as planner
import home_base_edit_kit as edits
import home_base_request_kit as request
import home_base_room_kit as room
import torch
from home_base_pack import _write
from home_base_prepare import encoded, private_path, sha
from safetensors.torch import load

# scope_0 is shared with the panel/relay path. Keep it and every other
# reviewer fixed, including presence, room, withdrawal and request checks.
_ALLOWED = {"power", "scope_1", "scope_2"}


def _read(path, pin):
    if path.is_symlink() or not path.is_file():
        raise ValueError("invalid_source_file")
    raw = path.read_bytes()
    if sha(raw) != pin:
        raise ValueError("source_changed")
    return raw


def _changed(before, after, *, place_index=None, paired_location_panel=False):
    if type(paired_location_panel) is not bool or (paired_location_panel and place_index is not None):
        raise ValueError("invalid_location_variant")
    a, b = load(before), load(after)
    if a.keys() != b.keys():
        raise ValueError("different_review_inventory")
    changes = {k.split(".")[0] for k in a if not torch.equal(a[k], b[k])}
    if paired_location_panel:
        if changes != {f"paired_place_{i}" for i in range(3)}:
            raise ValueError("expected_full_paired_location_panel")
    elif place_index is not None:
        if type(place_index) is not int or place_index not in range(3):
            raise ValueError("invalid_location_reviewer")
        if changes != {f"original_place_{place_index}"}:
            raise ValueError("expected_one_location_reviewer")
    elif not changes or not changes <= _ALLOWED:
        raise ValueError("expected_lamp_reviewer_changes_only")
    return sorted(changes)


def _copy_core(src, dst, pin):
    # Only the allowlist from the verified, pinned kit. Exclude empty
    # directories and any files added after verification.
    marker = _read(src / "kit.json", pin)
    dst.mkdir(mode=0o700)
    for name, digest in json.loads(marker)["files"].items():
        original, dest = src / name, dst / name
        if not original.resolve().is_relative_to(src.resolve()) or not dest.resolve().is_relative_to(
            dst.resolve()
        ):
            raise ValueError("unexpected_core_path")
        dest.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        _write(dest, _read(original, digest))
    _write(dst / "kit.json", marker)


def _members(root, names, entries, factory):
    return tuple(
        factory(root / name, meta["digest"], meta["design"], tuple(meta["chars"]))
        for name, meta in zip(names, entries, strict=True)
    )


def derive(
    model, bundle, pin, reviews, reviews_sha256, output, *, place_index=None, paired_location_panel=False
):
    """Check every parent digest before copying. Never train or open a gateway."""
    private_path(output)
    private_path(reviews)
    if (
        output.exists()
        or output.is_symlink()
        or not output.parent.is_dir()
        or any(output.resolve().is_relative_to(p.resolve()) for p in (model, bundle))
    ):
        raise ValueError("new_private_output_required")
    room.verify(model, bundle, pin)
    src = bundle / "request"
    base = src / "planner"
    top = json.loads(_read(bundle / "room.json", pin))
    req = json.loads(_read(src / "request.json", top["parent"]))
    meta = json.loads(_read(base / "bundle.json", req["planner"]))
    revision = json.loads(_read(src / "edits" / "edits.json", req["edits"]))
    previous = _read(base / "review.safetensors", meta["reviews"])
    core = base / "core"
    inventory = json.loads(_read(core / "kit.json", meta["core"]))
    receipt = json.loads(_read(core / "receipt.json", inventory["files"]["receipt.json"]))
    raw, _ = planner._reviews(reviews, reviews_sha256, receipt)
    changes = _changed(previous, raw, place_index=place_index, paired_location_panel=paired_location_panel)

    output.mkdir(mode=0o700)
    inner = output / "request"
    dest = inner / "planner"
    inner.mkdir(mode=0o700)
    dest.mkdir(mode=0o700)
    _copy_core(core, dest / "core", meta["core"])
    _write(dest / "review.safetensors", raw)
    marker = encoded(planner._manifest(meta["core"], reviews_sha256, meta["base"]))
    _write(dest / "bundle.json", marker)
    new_pin = sha(marker)
    entries = {
        k: (src / "edits" / (k + ".safetensors"), v["digest"], v["design"], tuple(v["chars"]))
        for k, v in revision["heads"].items()
    }
    edit_pin = edits.pack(inner / "edits", new_pin, entries)
    purpose = _members(src, request._MEMBERS, req["members"], request.panel.Checkpoint)
    parent = request.seal(model, inner, new_pin, edit_pin, purpose, check_count=req["check_count"])
    effects = _members(bundle, room._MEMBERS, top["effects"], room.effects.Checkpoint)
    digest = room.seal(model, output, parent, effects)
    return dict(
        format=room.VERSION,
        mode="advice",
        source=pin,
        digest=digest,
        reviews=reviews_sha256,
        changed=changes,
        device_commands=0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "bundle", "reviews", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--digest", required=True, dest="pin")
    parser.add_argument("--reviews-sha256", required=True)
    location = parser.add_mutually_exclusive_group()
    location.add_argument(
        "--place-index", type=int, choices=range(3), help="Change only this location reviewer."
    )
    location.add_argument(
        "--paired-location-panel",
        action="store_true",
        help="Change all three paired location reviewers together and nothing else.",
    )
    options = vars(parser.parse_args())
    torch.set_num_threads(1)
    try:
        result = derive(**options)
    except Exception:
        parser.error("Room kit derivation failed. Check digests, model compatibility and private paths.")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
