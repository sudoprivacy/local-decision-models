"""One offline 9B batch per request, followed by private scope and revision checks.

Read synthetic or approved local room exports, never accept a URL. A matching
manifest verifies identities only. This CLI has no path to a device or server.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import home_base_role_replay as roles
import home_base_span_replay as spans
import home_base_values as values
import torch
from home_base_prepare import encoded, private_path, sha
from home_base_replay import check_schema, checked_adapter, runtime

VERSION = "home.offline.revision.v2"
TRIAL = "home.offline.revision.v3"
COUNTED_TRIAL = "home.offline.counted.pair.v1"
LEVEL_TRIAL = "home.offline.counted.pair.levels.v1"
HEADS = ("scope", "revision", "omission")
COUNTED_HEADS = HEADS + ("first", "second")


def _metadata(data, *, counted=False):
    value = json.loads(data)
    if type(value) is not dict or set(value) != {"format", "adapter", "heads"}:
        raise ValueError("invalid_trial_manifest")
    if (
        type(counted) is not bool
        or value["format"] != (COUNTED_TRIAL if counted else VERSION)
        or type(value["heads"]) is not dict
        or set(value["heads"]) != set(COUNTED_HEADS if counted else HEADS)
    ):
        raise ValueError("invalid_trial_format")
    for row in value["heads"].values():
        if type(row) is not dict or set(row) != {"design", "ckpt", "chars"} or type(row["chars"]) is not list:
            raise ValueError("invalid_head_metadata")
    if encoded(value) != data:
        raise ValueError("noncanonical_trial_manifest")
    return value


def load_heads(path, digest, weights, *, counted=False):
    directory = private_path(Path(path))
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("invalid_trial_directory")
    meta = directory / "heads.json"
    if meta.is_symlink() or not meta.is_file() or not 0 < meta.stat().st_size <= 350_000:
        raise ValueError("invalid_trial_metadata")
    raw = meta.read_bytes()
    if sha(raw) != digest:
        raise ValueError("trial_manifest_mismatch")
    spec = _metadata(raw, counted=counted)
    if spec["adapter"] != weights:
        raise ValueError("wrong_9b_adapter")
    heads = {}
    for name, row in spec["heads"].items():
        dest = directory / (name + ".safetensors")
        opts = dict(digest=row["ckpt"], design=row["design"], chars=tuple(row["chars"]))
        if name in ("omission", "first", "second"):
            heads[name] = spans.restore(dest, **opts)
        else:
            heads[name] = roles.restore(dest, revision=name == "revision", **opts)
    if counted:
        from itertools import combinations

        for a, b in combinations(("omission", "first", "second"), 2):
            if heads[a].lookup == heads[b].lookup and all(
                torch.equal(x, y) for x, y in zip(heads[a].parameters(), heads[b].parameters(), strict=True)
            ):
                raise ValueError("repeated_detector")
    return heads


def submit(record, score, heads, *, counted=False, level_counts=False):
    """Return one advice result, never the most favorable of several alternatives."""
    start = time.perf_counter_ns()
    if counted and set(heads) != set(COUNTED_HEADS):
        raise ValueError("expected_counted_heads")
    result = roles.replay(
        record,
        score,
        heads["scope"],
        heads["omission"],
        paired_channels=True,
        revision=heads["revision"],
        counted=counted,
        level_counts=level_counts,
    )
    plan = result["plans"]["guarded_revision"]
    if plan["mode"] != "advice" or plan["executed"] is not False:
        raise ValueError("expected_offline_proposal")
    if plan["route"] == "write":
        room = roles.from_snapshot(
            record["room"], record["snapshot"], registered_scenes=tuple(record.get("registered_scenes", ()))
        )
        if counted:
            import home_base_counted_pair as interface

            if level_counts:
                interface = interface.LevelCounts
        else:
            interface = roles.turn
        if plan["request_binding"] != interface.binding(room, record["text"]):
            raise ValueError("input_changed")
        if not values.proposal_covered(room, record["text"], plan):
            plan = dict(plan, route="stop", steps=[], preserve=[], abstained="value_coverage_conflict")
        elif counted and interface.matched_extra(room, record["text"], heads["first"], heads["second"]):
            plan = dict(plan, route="stop", steps=[], preserve=[], abstained="matched_extra_target")
    return dict(
        plan=plan,
        trial=LEVEL_TRIAL if level_counts else COUNTED_TRIAL if counted else TRIAL,
        scope_checked=result["scope_checked"],
        revision_checked=result["revision_ms"] > 0,
        scope_ms=result["scope_ms"],
        revision_ms=result["revision_ms"],
        local_ms=(time.perf_counter_ns() - start) / 1e6,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "adapter", "receipt", "heads", "input", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--heads-sha256", required=True)
    p.add_argument("--input-sha256", required=True)
    p.add_argument("--counted-pair", action="store_true", help="Use the offline two-lamp count review")
    args = p.parse_args()
    for path in (args.model, args.adapter, args.receipt, args.heads, args.input, args.output):
        private_path(path)
    if args.output.exists() or args.output.is_symlink():
        raise ValueError("new_private_output_required")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    torch.set_num_threads(1)
    receipt = json.loads(args.receipt.read_bytes())
    if receipt.get("trial", TRIAL) != (COUNTED_TRIAL if args.counted_pair else TRIAL):
        raise ValueError("trial_mode_mismatch")
    check_schema(receipt, lamp_groups=True, turn_review=True)
    if sha((args.model / "config.json").read_bytes()) != receipt["inputs"]["model_config_sha256"]:
        raise ValueError("wrong_base_model_config")
    weights = checked_adapter(args.adapter, receipt)
    heads = load_heads(args.heads, args.heads_sha256, weights, counted=args.counted_pair)
    frozen = args.input.read_bytes()
    if not frozen.strip() or sha(frozen) != args.input_sha256:
        raise ValueError("wrong_trial_input")
    score = runtime(args.model, args.adapter, receipt)
    count = 0
    with open(args.output, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
        for line in frozen.splitlines():
            result = submit(json.loads(line), score, heads, counted=args.counted_pair)
            stream.write(encoded(result) + b"\n")
            stream.flush()
            count += 1
    print(json.dumps(dict(proposals=count, device_commands=0, sha256=sha(args.output.read_bytes()))))


if __name__ == "__main__":
    main()
