"""Local 9B plan preview with independent confirmation of preserved channels.

Use a verified three-head kit and a trusted local copy of this module. Input
is a private room export, never a service URL. No dispatch, signing or grants.
"""

from __future__ import annotations

import argparse
import json
import os
from copy import deepcopy
from pathlib import Path

import home_base_channel_referee as alternative
import home_base_channel_review as review
import home_base_pack as pack
import home_base_scope_trial as trial
import home_base_turn as turn
import torch
from home_base_prepare import encoded, private_path, sha
from home_base_score import score_batch

from ldm import home_base as h
from ldm.home_base_yeelight import _step

VERSION = "home.offline.channel-consensus.v1"
_FLAGS = dict(lamp_groups=True, turn_review=True, scope_trial=True)


_input = alternative._input


def submit(record, score, heads, *, referee=None):
    """One model batch, one advice result. Never select a plan using its label."""
    row = deepcopy(record)
    room = _input(row)
    text = row["text"]
    trace = score_batch(turn.questions(room, text), score, turn_review=True)
    key, arms = review._replay(row, trace, heads)
    chosen = arms["agreed"] if referee is None else alternative._match(room, text, trace, arms, referee)
    changed = chosen != arms["base"]
    if changed and (
        arms["base"] != h.Decision("stop")
        or chosen.route != "write"
        or len(chosen.steps) != 1
        or len(chosen.preserve) != 1
        or chosen != arms["bound"]
        or chosen != turn.resolve(room, text, [v[0] for v in trace["votes"]])
    ):
        raise ValueError("unexpected_channel_revision")
    if key != turn.binding(room, text):
        raise ValueError("input_changed")
    return dict(
        trial=VERSION if referee is None else alternative.VERSION,
        channel_consensus=changed,
        plan=dict(
            schema=turn.VERSION,
            mode="advice",
            executed=False,
            request_binding=key,
            route=chosen.route,
            steps=[_step(*s) for s in chosen.steps],
            preserve=list(chosen.preserve),
            inference_ms=trace["ms"],
        ),
    )


def load_runtime(model, kit, digest, *, referee=None, referee_sha256=None):
    if (referee is None) != (referee_sha256 is None):
        raise ValueError("incomplete_referee_binding")
    model, kit = Path(model), Path(kit)
    info = pack.verify(model, kit, digest, **_FLAGS)
    for rel in pack._sources(True, True, True):
        if pack.digest(pack.ROOT / rel) != pack.digest(kit / "runtime" / rel):
            raise ValueError("different_kit_runtime")
    receipt = json.loads((kit / "receipt.json").read_bytes())
    heads = trial.load_heads(kit / "heads", info["heads_sha256"], receipt["candidate"])
    head = alternative.load(referee, referee_sha256, digest) if referee is not None else None
    score = trial.runtime(model, kit / "adapter", receipt)
    if pack.verify(model, kit, digest, **_FLAGS) != info:
        raise ValueError("kit_changed_during_load")
    return score, heads, head


def load(model, kit, digest, *, referee=None, referee_sha256=None):
    score, heads, head = load_runtime(model, kit, digest, referee=referee, referee_sha256=referee_sha256)
    return lambda record: submit(record, score, heads, referee=head)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "kit", "input", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--referee", type=Path)
    parser.add_argument("--referee-sha256")
    parser.add_argument("--input-sha256", required=True)
    args = parser.parse_args()
    for path in (args.model, args.kit, args.input, args.output):
        private_path(path)
    if (
        args.output.exists()
        or args.output.is_symlink()
        or (args.referee is not None and args.output.resolve().is_relative_to(args.referee.resolve()))
        or any(args.output.resolve().is_relative_to(p.resolve()) for p in (args.kit, args.model))
    ):
        raise ValueError("new_private_output_required")
    data = args.input.read_bytes()
    if not data.strip() or sha(data) != args.input_sha256:
        raise ValueError("wrong_preview_input")
    rows = [json.loads(line) for line in data.splitlines()]
    for row in rows:
        _input(row)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    torch.set_num_threads(1)
    preview = load(
        args.model, args.kit, args.digest, referee=args.referee, referee_sha256=args.referee_sha256
    )
    with open(args.output, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
        for row in rows:
            stream.write(encoded(preview(row)) + b"\n")
            stream.flush()
    pack.verify(args.model, args.kit, args.digest, **_FLAGS)
    print(json.dumps(dict(proposals=len(rows), device_commands=0, sha256=pack.digest(args.output))))


if __name__ == "__main__":
    main()
