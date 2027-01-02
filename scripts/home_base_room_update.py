"""Pin a two-lamp review update to an existing local room kit.

One compact safetensors file, one 9B scoring session. No service keys,
training labels, transport, model retries or device commands in this module.
"""

from __future__ import annotations

import argparse
import json
import os
from copy import deepcopy
from pathlib import Path

import home_base_contact_kit as contact
import home_base_direction_specialist as direction
import home_base_landmark_review as landmark
import home_base_room_kit as kit
import home_base_scope_specialist as scope
import home_base_set_session as groups
import home_base_values as values
import torch
from home_base_pack import _write
from home_base_prepare import encoded, private_path, sha
from safetensors.torch import load as tensors

from ldm import home_base as home

VERSION = "home.room.pair-update.v1"
_PARTS = {
    "locations": ("paired_place_0", "paired_place_1", "paired_place_2"),
    "direction": ("power",),
    "landmark": ("omission",),
    "scope": ("scope_1", "scope_2"),
    "verifier": ("power",),
}
# Additional runtime sources above the sealed parent.
_SOURCES = (
    "room_update",
    "room_service",
    "room_cli",
    "room_variant",
    "direction_specialist",
    "landmark_review",
    "scope_specialist",
    "set_session",
    "lamp_sets",
    "lamp_family",
    "preview_wire",
    "preview_worker",
)


def _binding(parent, original):
    folder = Path(__file__).parent
    code = {k: sha((folder / f"home_base_{k}.py").read_bytes()) for k in _SOURCES}
    key = sha(encoded([VERSION, kit.amounts.kit.edits._pin(parent), sha(original), code]))
    return torch.tensor(list(bytes.fromhex(key)), dtype=torch.uint8)


def _read(path, digest=None, limit=contact.base._LIMIT):
    private_path(path)
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= limit:
        raise ValueError("invalid_update_source")
    raw = path.read_bytes()
    if len(raw) > limit or (digest is not None and sha(raw) != digest):
        raise ValueError("update_digest_mismatch")
    return raw


def _original(root, parent):
    """Recheck the hash chain when reading the already verified planner a second time."""
    top = json.loads(_read(root / "room.json", parent))
    request = json.loads(_read(root / "request" / "request.json", top["parent"]))
    planner = root / "request" / "planner"
    bundle = json.loads(_read(planner / "bundle.json", request["planner"]))
    return _read(planner / "review.safetensors", bundle["reviews"])


def pack(parent, original, parts):
    """Each supplied variant must be a separate delta from the same review file."""
    if set(parts) != set(_PARTS):
        raise ValueError("incomplete_update")
    base = tensors(original)
    result = {"binding": _binding(parent, original)}
    for key, allowed in _PARTS.items():
        raw, digest = parts[key]
        if type(raw) is not bytes or not 0 < len(raw) <= contact.base._LIMIT or sha(raw) != digest:
            raise ValueError("update_digest_mismatch")
        x = tensors(raw)
        if x.keys() != base.keys() or {k.split(".")[0] for k in x if not torch.equal(x[k], base[k])} != set(
            allowed
        ):
            raise ValueError("unexpected_reviewer_changes")
        result.update({key + "/" + k: v for k, v in x.items() if k.split(".")[0] in allowed})
    return contact.base._serialize(result)


def _selector(parent, original, training, raw):
    items = tensors(raw)
    bound = items.pop("binding", None)
    if bound is None or bound.dtype != torch.uint8 or not torch.equal(bound, _binding(parent, original)):
        raise ValueError("wrong_parent_or_runtime")
    base = tensors(original)
    updates = {}
    for key, allowed in _PARTS.items():
        part = {}
        for name, value in base.items():
            if name.split(".")[0] in allowed:
                other = items.pop(key + "/" + name, None)
                if other is None or other.dtype != value.dtype:
                    raise ValueError("invalid_update_layer")
                part[name] = other
        changed = {k.split(".")[0] for k, v in part.items() if not torch.equal(base[k], v)}
        if changed != set(allowed):
            raise ValueError("missing_reviewer_change")
        updates[key] = part
    if items:
        raise ValueError("extra_update_layer")

    def weights(*names):
        merged = base.copy()
        for name in names:
            merged.update(updates[name])
        content = contact.base._serialize(merged)
        return content, sha(content)

    def options(key):
        opts = contact.restore(*weights(key), training)
        opts["models"]["check_count"] = True
        return opts

    locations = options("locations")["models"]["paired_place"]
    power = options("direction")["models"]["power"]
    extra = options("landmark")["models"]["heads"]["omission"]
    revised = options("scope")["models"]["scope"]
    select_scope = scope.build(weights(), weights("scope"), training, contrast_power=weights("verifier"))
    prior = contact.restore(original, sha(original), training)
    models = prior["models"]
    original_power = models["power"]
    select_landmark = landmark.build(models["heads"]["omission"], extra, locations)

    def choose(record, trace):
        room = kit.amounts._input(record)
        text = record["text"]
        row = direction.effects.encode(room, text)
        pair = [direction.effects.numbers.predict(net, [row])[0] for net in (original_power, power)]
        change = direction.select(*pair) is direction.Arm.SPECIALIST
        place = select_landmark(room, text) is landmark.Arm.LANDMARK
        active = select_scope(record, trace) is scope.Arm.SPECIALIST
        # Never mutate shared options. The next request may take another branch.
        heads = dict(models["heads"], omission=extra) if place else models["heads"]
        chosen = dict(
            models,
            heads=heads,
            power=power if change else original_power,
            paired_place=locations,
            scope=revised if active else models["scope"],
            check_count=True,
        )
        return dict(prior, models=chosen), (change, place, active)

    return choose


def _factory(pin, select, opts, edits, purpose, guard):
    def individual(score):
        normal = kit._reviewer(pin, score, opts, edits, purpose, guard)

        def review(record):
            source = deepcopy(record)
            room = kit.amounts._input(source)
            text = source["text"]
            refs = home._reference_spans(room.devices, text)
            if (
                len(refs) != 2
                or refs[0][2] == refs[1][2]
                or any(d.kind != "lamp" for _, _, d in refs)
                or values._sources(room, text) != []
            ):
                return normal(source)

            batch = kit.room.replay.questions(source, final_state=True)
            trace = kit.room.score_batch(batch, score, turn_review=True)
            selected, arms = select(source, deepcopy(trace))
            # Replay only the identical first batch. The sealed parent alone can
            # request one additional checked timing batch for an explicit delay.
            calls = 0

            def reuse(rows):
                nonlocal calls
                calls += 1
                if calls == 1:
                    if rows != [(q["state"], q["question"]) for q in batch]:
                        raise ValueError("wrong_review_batch")
                    return deepcopy([p for _, p in trace["votes"]]), trace["ms"]
                return score(rows)

            key = sha(encoded([VERSION, pin, arms]))
            result = kit._reviewer(key, reuse, selected, edits, purpose, guard)(source)
            if result.trace != trace or source != record or calls != 1 + int(result.timing is not None):
                raise ValueError("inconsistent_updated_review")
            return result

        return review

    return individual


def _prepare(model, root, pin, update):
    raw = _read(update, kit.amounts.kit.edits._pin(pin))
    parent = sha(_read(root / "room.json", limit=1024 * 1024))
    info, training, opts, edits, purpose, guard = kit._checked(model, root, parent)
    if not info["check_count"]:
        raise ValueError("counted_room_required")
    original = _original(root, parent)
    select = _selector(parent, original, training, raw)
    return parent, training, select, opts, edits, purpose, guard


def load(model, root, pin, update, *, lamp_sets=False, room_options=False):
    """Use the update file's digest as the session identity, even for parent-only requests."""
    parent, training, select, opts, edits, purpose, guard = _prepare(model, root, pin, update)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    score = contact.base.replay.runtime(model, root / "request" / "planner" / "core" / "adapter", training)
    individual = _factory(pin, select, opts, edits, purpose, guard)
    if not lamp_sets:
        return individual(score)

    def factory(call):
        return kit._reviewer(parent, call, opts, edits, purpose, guard)

    return groups.build(factory, score, room_options=room_options, individual_factory=individual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    seal = commands.add_parser("seal")
    verify = commands.add_parser("verify")
    for p in seal, verify:
        for arg in ("bundle", "model", "update"):
            p.add_argument("--" + arg, required=True, type=Path)
        p.add_argument("--digest", required=True)
    for name in _PARTS:
        seal.add_argument("--" + name, nargs=2, metavar=("WEIGHTS", "SHA256"), required=True)
    args = parser.parse_args()
    try:
        torch.set_num_threads(1)
        target = private_path(args.update)
        digest = args.digest
        if args.mode == "seal":
            info, training, *_ = kit._checked(args.model, args.bundle, digest)
            if not info["check_count"]:
                raise ValueError("counted_room_required")
            original = _original(args.bundle, digest)
            parts = {}
            for name in _PARTS:
                path, pin = getattr(args, name)
                parts[name] = (_read(Path(path), pin), pin)
            payload = pack(digest, original, parts)
            _selector(digest, original, training, payload)
            if target.resolve().is_relative_to(args.bundle.resolve()) or target.resolve().is_relative_to(
                args.model.resolve()
            ):
                raise ValueError("external_update_required")
            _write(target, payload)
            digest = sha(payload)
        parent, *_ = _prepare(args.model, args.bundle, digest, target)
        print(
            encoded(
                dict(format=VERSION, parent=parent, digest=digest, mode="advice", device_commands=0)
            ).decode()
        )
    except Exception:
        parser.error("Cannot verify private review update, room kit or supplied digests.")


if __name__ == "__main__":
    main()
