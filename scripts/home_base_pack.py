"""Build or verify a private, offline 9B evaluation kit. Never installs a service.

A matching digest checks integrity only. The operator must independently
provision a trusted NF4 base and runtime. A kit grants no device access.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from home_base_prepare import ROOT, _interface, encoded, private_path, sha, verify_interface
from home_base_replay import FILES, check_schema, checked_adapter
from home_target_score import digest

SOURCES = (
    "src/ldm/__init__.py",
    "src/ldm/contracts.py",
    "src/ldm/home_setup.py",
    "src/ldm/home_base.py",
    "src/ldm/home_base_scope.py",
    "src/ldm/home_base_yeelight.py",
    "scripts/home_swift_plugin.py",
    "scripts/home_target_score.py",
    "scripts/home_base_replay.py",
)
KIT = "home.offline.eval.v1"
SCOPE_KIT = "home.offline.scope-kit.v1"
SCOPE_SOURCES = (
    "scripts/home_base_grade.py",
    "scripts/home_base_missing.py",
    "scripts/home_base_active_roles.py",
    "scripts/home_base_role_mentor.py",
    "scripts/home_base_role_mentor_audit.py",
    "scripts/home_base_role_numbers.py",
    "scripts/home_base_role_replay.py",
    "scripts/home_base_target_spans.py",
    "scripts/home_base_span_replay.py",
    "scripts/home_base_values.py",
    "scripts/home_base_scope_trial.py",
)
COUNTED_SOURCES = (
    "scripts/home_base_scope_prompt_study.py",
    "scripts/home_base_scope_prompt_replay.py",
    "scripts/home_base_counted_pair.py",
)
GROUP_SOURCES = SOURCES + (
    "scripts/home_base_prepare.py",
    "scripts/home_base_score.py",
    "scripts/home_base_lamp_groups.py",
)


def _write(path, data):
    with open(path, "xb", opener=lambda p, f: os.open(p, f, 0o600)) as stream:
        stream.write(data)


def _sources(lamp_groups, turn_review, scope_trial=False, counted_pair=False):
    if type(counted_pair) is not bool or (counted_pair and scope_trial is not True):
        raise ValueError("scope_trial_required")
    if type(scope_trial) is not bool or (
        scope_trial and (lamp_groups is not True or turn_review is not True)
    ):
        raise ValueError("whole_turn_required")
    if turn_review:
        return (
            GROUP_SOURCES
            + ("scripts/home_base_turn.py",)
            + (SCOPE_SOURCES if scope_trial else ())
            + (COUNTED_SOURCES if counted_pair else ())
        )
    return GROUP_SOURCES if lamp_groups else SOURCES


def _payload(
    adapter, weights, *, lamp_groups=False, turn_review=False, scope_trial=False, counted_pair=False
):
    # Replay enforces that every private input lives outside its code root.
    sources = {
        "runtime/" + k: ROOT / k for k in _sources(lamp_groups, turn_review, scope_trial, counted_pair)
    }
    if any(
        src.is_symlink() or not src.is_file() or not src.resolve().is_relative_to(ROOT)
        for src in sources.values()
    ):
        raise ValueError("invalid_runtime_source")
    paths = sources | {"adapter/" + name: adapter / name for name in FILES}
    hashes = {k: digest(src) for k, src in sources.items()} | {"adapter/" + k: v for k, v in weights.items()}
    return paths, hashes


def _config(model):
    raw = (model / "config.json").read_bytes()
    if json.loads(raw).get("model_type") != "qwen3_5":
        raise ValueError("base_model_type")
    return sha(raw)


def _heads(directory, expected, weights, *, counted=False):
    # Load only the private tensor files named by the pinned, canonical head manifest.
    # Compare against its declared checksums again while copying, not a fresh file scan.
    import home_base_scope_trial as trial

    trial.load_heads(directory, expected, weights, counted=counted)
    data = (directory / "heads.json").read_bytes()
    if sha(data) != expected:
        raise ValueError("trial_manifest_mismatch")
    info = json.loads(data)
    return {"heads/heads.json": expected} | {
        f"heads/{name}.safetensors": info["heads"][name]["ckpt"]
        for name in (trial.COUNTED_HEADS if counted else trial.HEADS)
    }


def build(
    model,
    adapter,
    receipt,
    manifest,
    output,
    *,
    lamp_groups=False,
    turn_review=False,
    scope_trial=False,
    counted_pair=False,
    heads=None,
    heads_sha256=None,
):
    if output.is_symlink():
        raise ValueError("invalid_kit_path")
    model, adapter, receipt, manifest, output = [
        private_path(p).resolve() for p in (model, adapter, receipt, manifest, output)
    ]
    if output.exists() or any(output.is_relative_to(p) for p in (model, adapter)):
        raise ValueError("new_private_output_required")
    raw = manifest.read_bytes()
    design = json.loads(raw)
    interface = verify_interface(design, lamp_groups=lamp_groups, turn_review=turn_review)
    record = json.loads(receipt.read_bytes())
    check_schema(record, lamp_groups=lamp_groups, turn_review=turn_review)
    inputs = record["inputs"]
    weights = checked_adapter(adapter, record)
    paths, hashes = _payload(
        adapter,
        weights,
        lamp_groups=lamp_groups,
        turn_review=turn_review,
        scope_trial=scope_trial,
        counted_pair=counted_pair,
    )
    if scope_trial:
        if heads is None or heads_sha256 is None or design.get("joint_supervision") is not True:
            raise ValueError("joint_heads_required")
        heads = private_path(Path(heads))
        if output.is_relative_to(heads.resolve()):
            raise ValueError("new_private_output_required")
        head_hashes = _heads(heads, heads_sha256, weights, counted=counted_pair)
        paths.update({key: heads / Path(key).name for key in head_hashes})
        hashes.update(head_hashes)
    elif heads is not None or heads_sha256 is not None:
        raise ValueError("unexpected_heads")
    base = _config(model)
    if (
        design["source"] != hashes["runtime/src/ldm/home_base.py"]
        or (
            lamp_groups and design["lamp_groups_source"] != hashes["runtime/scripts/home_base_lamp_groups.py"]
        )
        or (turn_review and design["turn_review_source"] != hashes["runtime/scripts/home_base_turn.py"])
        or inputs["schema"] != interface.VERSION
        or inputs["manifest_sha256"] != sha(raw)
        or inputs["train_sha256"] != design["files"]["train.jsonl"]
        or inputs["plugin_sha256"] != hashes["runtime/scripts/home_swift_plugin.py"]
        or inputs["model_config_sha256"] != base
        or design["no_overlap"] is not True
        or type(record["steps"]) is not int
        or not 1 <= record["steps"] <= 80
        or inputs["accumulation"] != 4
        or design["rows"] != record["steps"] * 4
    ):
        raise ValueError("inconsistent_training_artifacts")
    # Copy a strict allowlist, never the training output tree. The manifest
    # is the completion marker; a failed copy must leave no valid kit.
    output.mkdir(mode=0o700)
    for key, path in paths.items():
        dest = output / key
        dest.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
        with path.open("rb") as src, open(dest, "xb", opener=lambda p, f: os.open(p, f, 0o600)) as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024)
        if digest(dest) != hashes[key]:
            raise ValueError("incomplete_copy")
    metadata = {"candidate": weights}
    trial_marker = {}
    if lamp_groups:
        metadata["schema"] = interface.VERSION
    if scope_trial:
        import home_base_scope_trial as trial

        trial_marker = {"trial": trial.COUNTED_TRIAL if counted_pair else trial.TRIAL}
        if counted_pair:
            metadata.update(trial_marker)
        metadata["inputs"] = {"schema": interface.VERSION, "model_config_sha256": base}
    payload = encoded(metadata)
    _write(output / "receipt.json", payload)
    hashes["receipt.json"] = sha(payload)
    kit = encoded(
        dict(
            format=SCOPE_KIT if scope_trial else KIT,
            schema=interface.VERSION,
            mode="advice",
            source_manifest=sha(raw),
            model_config=base,
            files=hashes,
            **trial_marker,
        )
    )
    _write(output / "kit.json", kit)
    return verify(
        model,
        output,
        sha(kit),
        lamp_groups=lamp_groups,
        turn_review=turn_review,
        scope_trial=scope_trial,
        counted_pair=counted_pair,
    )


def verify(
    model, output, expected, *, lamp_groups=False, turn_review=False, scope_trial=False, counted_pair=False
):
    private_path(model)
    private_path(output)
    if output.is_symlink() or (output / "kit.json").is_symlink():
        raise ValueError("invalid_kit_path")
    raw = (output / "kit.json").read_bytes()
    if sha(raw) != expected:
        raise ValueError("kit_digest_mismatch")
    meta = json.loads(raw)
    interface = _interface(lamp_groups, turn_review)
    sources = _sources(lamp_groups, turn_review, scope_trial, counted_pair)
    names = {"runtime/" + k for k in sources} | {"adapter/" + f for f in FILES} | {"receipt.json"}
    if scope_trial:
        import home_base_scope_trial as trial

        if meta.get("trial") != (trial.COUNTED_TRIAL if counted_pair else trial.TRIAL):
            raise ValueError("kit_trial_mismatch")
        names |= {"heads/heads.json"} | {
            f"heads/{n}.safetensors" for n in (trial.COUNTED_HEADS if counted_pair else trial.HEADS)
        }
    if (
        meta["format"] != (SCOPE_KIT if scope_trial else KIT)
        or meta["schema"] != interface.VERSION
        or meta["mode"] != "advice"
        or meta["model_config"] != _config(model)
        or set(meta["files"]) != names
    ):
        raise ValueError("kit_schema_mismatch")
    entries = list(output.rglob("*"))
    if any(p.is_symlink() or not p.resolve().is_relative_to(output.resolve()) for p in entries):
        raise ValueError("invalid_kit_path")
    actual = {p.relative_to(output).as_posix() for p in entries if not p.is_dir()}
    if actual != names | {"kit.json"} or any(
        not (output / k).is_file() or digest(output / k) != v for k, v in meta["files"].items()
    ):
        raise ValueError("kit_payload_mismatch")
    receipt = json.loads((output / "receipt.json").read_bytes())
    check_schema(receipt, lamp_groups=lamp_groups, turn_review=turn_review)
    weights = checked_adapter(output / "adapter", receipt)
    result = {"format": meta["format"], "digest": expected, "mode": "advice", "files": len(actual)}
    if scope_trial:
        if receipt.get("trial", trial.TRIAL) != meta["trial"]:
            raise ValueError("kit_trial_mismatch")
        if receipt.get("inputs") != {
            "schema": interface.VERSION,
            "model_config_sha256": meta["model_config"],
        }:
            raise ValueError("inconsistent_training_artifacts")
        head_digest = meta["files"]["heads/heads.json"]
        head_files = _heads(output / "heads", head_digest, weights, counted=counted_pair)
        if any(meta["files"][k] != v for k, v in head_files.items()):
            raise ValueError("kit_head_mismatch")
        result.update(heads_sha256=head_digest, trial=meta["trial"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("build")
    check = sub.add_parser("verify")
    for p in (make, check):
        p.add_argument("--model", type=Path, required=True)
        p.add_argument("--kit", type=Path, required=True)
        p.add_argument("--lamp-groups", action="store_true")
        p.add_argument("--turn-review", action="store_true")
        p.add_argument("--scope-trial", action="store_true")
        p.add_argument("--counted-pair", action="store_true")
    make.add_argument("--heads", type=Path)
    make.add_argument("--heads-sha256")
    for name in ("adapter", "receipt", "manifest"):
        make.add_argument("--" + name, type=Path, required=True)
    check.add_argument("--digest", required=True)
    args = parser.parse_args()
    try:
        result = (
            build(
                args.model,
                args.adapter,
                args.receipt,
                args.manifest,
                args.kit,
                lamp_groups=args.lamp_groups,
                turn_review=args.turn_review,
                scope_trial=args.scope_trial,
                counted_pair=args.counted_pair,
                heads=args.heads,
                heads_sha256=args.heads_sha256,
            )
            if args.command == "build"
            else verify(
                args.model,
                args.kit,
                args.digest,
                lamp_groups=args.lamp_groups,
                turn_review=args.turn_review,
                scope_trial=args.scope_trial,
                counted_pair=args.counted_pair,
            )
        )
        print(json.dumps(result))
    except (ValueError, TypeError, KeyError, OSError, AttributeError):
        parser.error("Could not build or verify the private evaluation kit.")


if __name__ == "__main__":
    main()
