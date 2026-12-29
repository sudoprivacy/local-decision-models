"""Private offline replay with one 9B batch and a local location check.

No action transport, trusted-identity material, or external model connection.
A withheld draft is never included in the resulting suggestion.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from copy import deepcopy
from pathlib import Path

import home_base_channel_preview as channel
import home_base_place_targets as place
import torch
from home_base_prepare import encoded, private_path, sha

VERSION = "home.offline.place-preview.v1"


def _digest(value):
    if type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("invalid_place_digest")
    return value


def _exclusive(path, content):
    with open(path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as fp:
        fp.write(content)


def package(directory, weights, *, digest, design, chars, kit_digest, referee_digest):
    """Pair one already-trained CPU head with one immutable model kit and referee."""
    directory = private_path(Path(directory))
    place.restore(weights, digest=digest, design=design, chars=chars)
    content = weights.read_bytes()
    if sha(content) != digest:
        raise ValueError("place_file_changed")
    spec = encoded(
        dict(
            version=VERSION,
            base=_digest(kit_digest),
            referee=_digest(referee_digest),
            design=design,
            ckpt=_digest(digest),
            chars=chars,
        )
    )
    directory.mkdir(mode=0o700, exist_ok=False)
    _exclusive(directory / "place.safetensors", content)
    _exclusive(directory / "place.json", spec)
    load_head(directory, sha(spec), kit_digest, referee_digest)
    return sha(spec)


def load_head(directory, digest, kit_digest, referee_digest):
    folder = private_path(Path(directory))
    spec = folder / "place.json"
    if (
        folder.is_symlink()
        or spec.is_symlink()
        or not spec.is_file()
        or not 0 < spec.stat().st_size <= 200000
    ):
        raise ValueError("invalid_place_manifest")
    data = spec.read_bytes()
    if sha(data) != _digest(digest):
        raise ValueError("place_manifest_mismatch")
    obj = json.loads(data)
    if (
        type(obj) is not dict
        or set(obj) != {"version", "base", "referee", "design", "ckpt", "chars"}
        or obj["version"] != VERSION
        or obj["base"] != _digest(kit_digest)
        or obj["referee"] != _digest(referee_digest)
        or type(obj["chars"]) is not list
        or data != encoded(obj)
    ):
        raise ValueError("incompatible_place_trial")
    return place.restore(
        folder / "place.safetensors",
        digest=_digest(obj["ckpt"]),
        design=obj["design"],
        chars=tuple(obj["chars"]),
    )


def load_panel(paths, digests, kit, referee):
    if len(paths) not in (1, 3) or len(digests) != len(paths):
        raise ValueError("expected_one_or_three_place_models")
    models = tuple(load_head(p, d, kit, referee) for p, d in zip(paths, digests, strict=True))
    for i, model in enumerate(models):
        for other in models[:i]:
            if model.lookup == other.lookup and all(
                torch.equal(a, b) for a, b in zip(model.parameters(), other.parameters(), strict=True)
            ):
                raise ValueError("duplicate_place_weights")
    return models


def ballot(models, example):
    if type(models) is not tuple or len(models) not in (1, 3):
        raise ValueError("expected_one_or_three_place_models")
    ballots = tuple(place.predict(model, [example])[0] for model in models)
    return ballots[0] if len(ballots) == 1 else place.majority(ballots)


def submit(record, score, heads, referee, location):
    """Always run the original scope checks first. Never promote a non-action."""
    source = deepcopy(record)
    room = channel._input(source)
    text = source["text"]
    result = channel.submit(source, score, heads, referee=referee)
    plan = result["plan"]
    if (
        result["trial"] != channel.alternative.VERSION
        or plan["mode"] != "advice"
        or plan["executed"] is not False
        or plan["request_binding"] != channel.turn.binding(room, text)
        or encoded(source) != encoded(record)
    ):
        raise ValueError("unexpected_place_baseline")
    route = plan["route"]
    if route not in ("read", "inventory", "write", "stop", "mentor"):
        raise ValueError("unknown_place_route")
    check = route in ("read", "inventory", "write")
    withheld = False
    ms = 0
    if check:
        start = time.monotonic_ns()
        votes = ballot(location, place.encode(room, text))
        withheld = not place.in_scope(room, text, votes, [op["device"] for op in plan["steps"]])
        ms = (time.monotonic_ns() - start) / 1_000_000
    if withheld:
        plan = plan | dict(route="stop", steps=[], preserve=[])
    return dict(
        trial=VERSION,
        record=sha(encoded(source)),
        location_checked=check,
        location_withheld=withheld,
        location_ms=ms,
        plan=plan,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "kit", "referee", "input", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--place", type=Path, action="append", required=True)
    parser.add_argument("--place-sha256", action="append", required=True)
    for name in ("digest", "referee-sha256", "input-sha256"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    roots = (args.model, args.kit, args.referee, *args.place)
    for path in (*roots, args.input, args.output):
        private_path(path)
    if (
        args.output.exists()
        or args.output.is_symlink()
        or any(args.output.resolve().is_relative_to(path.resolve()) for path in roots)
    ):
        raise ValueError("new_private_output_required")
    data = args.input.read_bytes()
    if not data.strip() or sha(data) != args.input_sha256:
        raise ValueError("wrong_preview_input")
    rows = [json.loads(line) for line in data.splitlines()]
    for row in rows:
        channel._input(row)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    torch.set_num_threads(1)
    head_args = (args.place, args.place_sha256, args.digest, args.referee_sha256)
    location = load_panel(*head_args)
    score, heads, referee = channel.load_runtime(
        args.model, args.kit, args.digest, referee=args.referee, referee_sha256=args.referee_sha256
    )
    with open(args.output, "xb", opener=lambda name, flags: os.open(name, flags, 0o600)) as out:
        for row in rows:
            out.write(encoded(submit(row, score, heads, referee, location)) + b"\n")
            out.flush()
    channel.pack.verify(args.model, args.kit, args.digest, **channel._FLAGS)
    channel.alternative.load(args.referee, args.referee_sha256, args.digest)
    load_panel(*head_args)
    print(json.dumps(dict(proposals=len(rows), device_commands=0, sha256=channel.pack.digest(args.output))))


if __name__ == "__main__":
    main()
