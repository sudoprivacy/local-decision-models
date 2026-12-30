"""Build, verify and replay a private, offline home planner. No device transport.

Use the trusted checkout at both ends. Never execute code from a weight bundle.
Only the manifest, adapter, decision head and reviewer tensors are needed in
addition to that checkout and the separately provisioned, fingerprinted NF4 base.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import home_base_contact_kit as contact
import home_base_duration as duration
import home_base_pack as core
import torch
from home_base_prepare import ROOT, encoded, private_path, sha
from home_target_score import digest

VERSION = "home.offline.planner.v1"
_OPTIONS = dict(lamp_groups=True, turn_review=True)
# Pin the complete planner path, including lazily imported modules. Training
# histories, credentials and other unrelated files never enter the package.
_MODULES = (
    "home_base_action_contrasts",
    "home_base_active_roles",
    "home_base_bundle",
    "home_base_channel_preview",
    "home_base_channel_referee",
    "home_base_channel_review",
    "home_base_channel_study",
    "home_base_checkpoint_compare",
    "home_base_contact_effects",
    "home_base_contact_kit",
    "home_base_contact_preview",
    "home_base_contrast_preview",
    "home_base_counted_pair",
    "home_base_direction_preview",
    "home_base_duration",
    "home_base_final_effects",
    "home_base_grade",
    "home_base_lamp_groups",
    "home_base_missing",
    "home_base_mixed_intent",
    "home_base_pack",
    "home_base_place_preview",
    "home_base_place_targets",
    "home_base_power_head",
    "home_base_prepare",
    "home_base_readout",
    "home_base_replay",
    "home_base_review_compare",
    "home_base_review_kit",
    "home_base_reviewed_preview",
    "home_base_role_mentor",
    "home_base_role_mentor_audit",
    "home_base_role_numbers",
    "home_base_role_replay",
    "home_base_room_spans",
    "home_base_scope_prompt_replay",
    "home_base_scope_prompt_study",
    "home_base_scope_trial",
    "home_base_score",
    "home_base_span_replay",
    "home_base_target_spans",
    "home_base_turn",
    "home_base_values",
    "home_option_order",
    "home_swift_plugin",
    "home_target_score",
)


def _unique(pairs):
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("duplicate_field")
    return record


def _runtime():
    names = set(core._sources(True, True)) | {f"scripts/{name}.py" for name in _MODULES}
    return {name: digest(ROOT / name) for name in sorted(names)}


def _base(model):
    """Fingerprint the deployed flat NF4 format, including tokenizer and every shard."""
    private_path(model)
    if model.is_symlink() or not model.is_dir():
        raise ValueError("invalid_base_path")
    entries = sorted(model.iterdir())
    if any(p.is_symlink() or not p.is_file() for p in entries):
        raise ValueError("invalid_base_entry")
    index = model / "model.safetensors.index.json"
    shards = set(json.loads(index.read_bytes(), object_pairs_hook=_unique)["weight_map"].values())
    if not shards or shards != {p.name for p in entries if p.suffix == ".safetensors"}:
        raise ValueError("invalid_base_shards")
    if not (model / "tokenizer.json").is_file() or any(
        p.suffix not in (".json", ".safetensors", ".txt", ".md") and p.name != "LICENSE" for p in entries
    ):
        raise ValueError("invalid_base_inventory")
    return sha(encoded([(p.name, digest(p)) for p in entries]))


def _reviews(path, expected, receipt):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > contact.base._LIMIT:
        raise ValueError("invalid_review_path")
    raw = path.read_bytes()
    return raw, contact.restore(raw, expected, receipt)


def _manifest(adapter, reviewers, base):
    return dict(
        format=VERSION,
        mode="advice",
        preview=contact.preview.SCOPE_VERSION,
        core=adapter,
        reviews=reviewers,
        base=base,
        runtime=_runtime(),
    )


def _report(meta, pin):
    return dict(
        format=VERSION,
        mode="advice",
        digest=pin,
        preview=meta["preview"],
        reviewers=len(contact._TYPES),
        device_commands=0,
    )


def build(model, adapter, receipt, manifest, reviews, reviews_sha256, bundle):
    """Create a fresh directory. Its completion marker is written last."""
    private_path(bundle)
    private_path(reviews)
    if (
        bundle.exists()
        or bundle.is_symlink()
        or any(bundle.resolve().is_relative_to(p.resolve()) for p in (model, adapter))
    ):
        raise ValueError("new_private_output_required")
    record = json.loads(private_path(receipt).read_bytes())
    if json.loads(private_path(manifest).read_bytes()).get("joint_supervision") is not True:
        raise ValueError("joint_training_required")
    raw, _ = _reviews(reviews, reviews_sha256, record)
    base = _base(model)
    bundle.mkdir(mode=0o700)
    inner = bundle / "core"
    summary = core.build(model, adapter, receipt, manifest, inner, **_OPTIONS)
    core._write(bundle / "review.safetensors", raw)
    meta = _manifest(summary["digest"], reviews_sha256, base)
    _check_contents(bundle, meta)
    payload = encoded(meta)
    core._write(bundle / "bundle.json", payload)
    return _report(meta, sha(payload))


def _check_contents(bundle, meta):
    inner = bundle / "core"
    files = json.loads((inner / "kit.json").read_bytes())["files"]
    if any(files["runtime/" + name] != meta["runtime"][name] for name in core._sources(True, True)):
        raise ValueError("core_runtime_mismatch")
    receipt = json.loads((inner / "receipt.json").read_bytes())
    _, opts = _reviews(bundle / "review.safetensors", meta["reviews"], receipt)
    return receipt, opts


def _checked(model, bundle, pin):
    private_path(bundle)
    if bundle.is_symlink() or {p.name for p in bundle.iterdir()} != {
        "bundle.json",
        "core",
        "review.safetensors",
    }:
        raise ValueError("invalid_bundle_inventory")
    marker = bundle / "bundle.json"
    if marker.is_symlink() or not marker.is_file() or marker.stat().st_size > 65536:
        raise ValueError("invalid_bundle_marker")
    raw = marker.read_bytes()
    if sha(raw) != pin:
        raise ValueError("bundle_digest_mismatch")
    meta = json.loads(raw)
    if raw != encoded(_manifest(meta["core"], meta["reviews"], meta["base"])):
        raise ValueError("planner_runtime_mismatch")
    core.verify(model, bundle / "core", meta["core"], **_OPTIONS)
    receipt, opts = _check_contents(bundle, meta)
    if _base(model) != meta["base"]:
        raise ValueError("planner_base_mismatch")
    return _report(meta, pin), receipt, opts


def verify(model, bundle, pin):
    return _checked(model, bundle, pin)[0]


def load(model, bundle, pin):
    """Verify everything before initializing a single local 9B scorer."""
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    _, receipt, opts = _checked(model, bundle, pin)
    score = contact.base.replay.runtime(model, bundle / "core" / "adapter", receipt)
    return duration.protect(contact.preview.build(score, **opts), score)


def replay(model, bundle, pin, source, output):
    """Read a bounded private batch once. Publish no partial output on invalid rows."""
    private_path(output)
    private_path(source)
    if (
        output.exists()
        or output.is_symlink()
        or any(output.resolve().is_relative_to(p.resolve()) for p in (bundle, model))
    ):
        raise ValueError("new_private_result_required")
    if not source.is_file() or source.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("invalid_private_batch")
    rows = source.read_bytes().splitlines()
    if not 1 <= len(rows) <= 4096 or any(len(row) > 262144 for row in rows):
        raise ValueError("invalid_private_batch")
    propose = load(model, bundle, pin)
    results = []
    for row in rows:
        record = json.loads(row, object_pairs_hook=_unique)
        result = propose(record)
        plan = result["plan"]
        if (
            result["record"] != sha(encoded(record))
            or result["trial"] != contact.preview.SCOPE_VERSION
            or plan["mode"] != "advice"
            or plan["executed"] is not False
        ):
            raise ValueError("invalid_planner_response")
        results.append(encoded(result) + b"\n")
    core._write(output, b"".join(results))
    return dict(format=VERSION, digest=pin, mode="advice", proposals=len(rows), device_commands=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    make, check, run = (commands.add_parser(name) for name in ("build", "verify", "replay"))
    for command in make, check, run:
        command.add_argument("--model", required=True, type=Path)
        command.add_argument("--bundle", required=True, type=Path)
    for key in ("adapter", "receipt", "manifest", "reviews"):
        make.add_argument("--" + key, required=True, type=Path)
    make.add_argument("--reviews-sha256", required=True)
    for command in check, run:
        command.add_argument("--digest", dest="pin", required=True)
    run.add_argument("--input", dest="source", required=True, type=Path)
    run.add_argument("--output", required=True, type=Path)
    options = vars(parser.parse_args())
    command = options.pop("command")
    os.umask(0o077)
    torch.set_num_threads(1)
    try:
        result = {"build": build, "verify": verify, "replay": replay}[command](**options)
    except Exception:
        parser.error("Offline planner failed. Check the private inputs, version and runtime.")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
