"""Verify or serve an opt-in, advice-only scene planner over the existing private room socket."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import home_base_registered_release as registered
import home_base_scene_review as review
import home_base_scene_selection as selection
import torch

KEYS = ("base", "handoff", "shadow", "original", "update")


@dataclass(frozen=True, repr=False)
class Trial:
    parent: registered.Package
    directory: Path | None
    manifest: str | None
    digest: str

    def start(self, pin):
        if pin != self.digest:
            raise ValueError("wrong_scene_digest")
        if self.directory is None:
            propose, _ = selection.start(self.parent, pin)
        else:
            propose, _ = review.start(self.parent, pin, self.directory, self.manifest)
        return propose


def prepare(parent, expected_parent, *, directory=None, manifest=None):
    if parent.digest != review._pin(expected_parent):
        raise ValueError("wrong_parent_digest")
    if (directory is None) != (manifest is None):
        raise ValueError("incomplete_scene_review")
    if directory is None:
        pin = selection.digest(expected_parent)
    else:
        review._load(directory, manifest)
        pin = review.digest(expected_parent, manifest)
    return Trial(parent, directory, manifest, pin)


def run(args):
    options = {k: getattr(args, k) for name in KEYS for k in (name, name + "_pin")}
    parent = registered.prepare(
        args.model,
        args.release,
        **options,
        lamp_update=args.lamp_update,
        lamp_update_pin=args.lamp_update_pin,
    )
    trial = prepare(parent, args.parent_digest, directory=args.scene_review, manifest=args.scene_review_pin)
    if args.digest is not None and args.digest != trial.digest:
        raise ValueError("wrong_scene_digest")
    if args.mode == "verify":
        return dict(
            verified=True,
            version=selection.VERSION if trial.directory is None else review.VERSION,
            digest=trial.digest,
            mode="advice",
        )
    if args.mode != "serve" or args.digest is None or args.catalog is None or args.directory is None:
        raise ValueError("missing_scene_configuration")
    catalog = registered.service.catalog(args.catalog, args.catalog_sha256)
    if not 1 <= len(catalog.get("registered_scenes", [])) <= 19:
        raise ValueError("invalid_scene_count")
    registered.serve(
        trial,
        args.digest,
        args.directory,
        args.catalog,
        args.catalog_sha256,
        seconds=args.seconds,
        requests=args.requests,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "serve"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--parent-digest", required=True)
    for name in (*KEYS, "lamp-update", "scene-review"):
        parser.add_argument("--" + name, type=Path, required=name in KEYS)
        parser.add_argument("--" + name + "-pin", required=name in KEYS)
    parser.add_argument("--digest")
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--catalog-sha256")
    parser.add_argument("--seconds", type=int)
    parser.add_argument("--requests", type=int)
    args = parser.parse_args(argv)
    os.umask(0o077)
    torch.set_num_threads(1)
    try:
        result = run(args)
    except Exception:
        parser.error("Cannot verify or serve this offline scene trial. Check the pinned files and limits.")
    if result is not None:
        print(json.dumps(result))


if __name__ == "__main__":
    main()
