"""Opt-in, offline lamp magnitude support on top of a verified request kit.

The 9B sees the original request and the additional numeric choices together.
The frozen local reviewers consume equivalent typed units. Both representations
are bound in a distinct receipt. No device operation, scheduling or cloud calls.
"""

from __future__ import annotations

import os
import re
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from time import monotonic_ns

import home_base_request_kit as kit
import home_base_spoken_percent as spoken
import home_base_turn as turn
import home_base_values as values
from home_base_channel_referee import _input
from home_base_channel_review import _decision
from home_base_prepare import encoded, sha
from home_base_score import score_batch

from ldm import home_base as h

VERSION = "home.offline.lamp-amount.v2"
_BRIGHTNESS_SCOPE = (
    "判断用户现在是否要求改变本房间的设备。不同的亮度写法都按目标值理解。保留原状的设备不算改动。"
    "若是教程、引述、否定、其他房间或要求不明就不操作。等待或条件要求交给老师。按需要改变的设备数选择。"
)
# The complement of a result (调到/设为/调成) can carry an absolute target.
# A bare proportion can instead be a relative change or a statement of fact.
_RESULT = re.compile(r"[到为至成]\s*$")


@dataclass(frozen=True, repr=False)
class Amounts:
    text: str
    bindings: tuple[tuple[str, int], ...]


def _parse(room, text):
    h._text(text, 300)
    if type(room) is not h.Room:
        raise ValueError("invalid_room")
    refs = h._reference_spans(room.devices, text)
    if (
        not 1 <= len(refs) <= 2
        or len({d.name for _, _, d in refs}) != len(refs)
        or any(d.kind != "lamp" for _, _, d in refs)
    ):
        return None
    start = refs[0][0]
    parts = [text[:start]]
    changed = False
    wanted = []
    for i, (lo, hi, device) in enumerate(refs):
        end = refs[i + 1][0] if i + 1 < len(refs) else len(text)
        tail = text[hi:end]
        matches = list(spoken._WORD.finditer(tail))
        if matches:
            if len(matches) != 1 or not _RESULT.search(tail[: matches[0].start()]):
                return None
            typed, name, pct = spoken._variant(room, text[lo:end])
            if name != device.name:
                return None
            parts.append(typed)
            wanted.append((name, pct))
            changed = True
        else:
            parts.append(text[lo:end])
            literals = list(h._UNIT.finditer(tail))
            if literals:
                if len(literals) != 1 or literals[0][2] not in ("%", "％"):
                    return None
                pct = int(literals[0][1])
                if not 1 <= pct <= 100 or not _RESULT.search(tail[: literals[0].start()]):
                    return None
                if spoken._RIGHT.search(tail[literals[0].end() :]):
                    return None
                wanted.append((device.name, pct))
    if not changed:
        return None
    canonical = "".join(parts)
    typed_refs = h._reference_spans(room.devices, canonical)
    if tuple(d for _, _, d in typed_refs) != tuple(d for _, _, d in refs):
        return None
    if values._sources(room, canonical) != [(n, ("%", pct)) for n, pct in wanted]:
        return None
    return Amounts(canonical, tuple(wanted))


def amounts(room, text):
    """Unsupported and ambiguous magnitudes stay on the original guarded path."""
    h._text(text, 300)
    if type(room) is not h.Room:
        raise ValueError("invalid_room")
    try:
        return _parse(room, text)
    except ValueError:
        return None


def _questions(room, text, args):
    numeric = turn.questions(room, args.text)
    batch = deepcopy(numeric)
    original = turn.questions(room, text)
    possible = {prefix + str(v) for _, v in args.bindings for prefix in ("brightness:", "others/brightness:")}
    for row, prior in zip(batch, original, strict=True):
        row["state"]["用户原话"] = text
        before = dict(zip(prior["codes"], prior["question"]["options"], strict=True))
        after = dict(zip(row["codes"], row["question"]["options"], strict=True))
        if (
            prior["state"] != row["state"]
            or prior["question"]["question"] != row["question"]["question"]
            or not before.items() <= after.items()
            or not after.keys() - before.keys() <= possible
        ):
            raise ValueError("changed_question")
    # Keep all labels, ordered choices and the independent final question unchanged.
    batch[0]["question"]["question"] = _BRIGHTNESS_SCOPE
    return batch, numeric


def _pipeline(score, opts, revision, check):
    core = kit.edits.core
    submit = kit.edits._wrap(
        core.duration.protect(core.contact.preview.build(score, **opts), score), revision
    )

    def invoke(record):
        result, _, elapsed = check(record, submit(record))
        return dict(result, review_ms=result["review_ms"] + elapsed)

    return invoke


def _allowed(room, args, raw, plan):
    decision = _decision(plan)
    if decision.route != "write":
        return True
    if decision != raw or not values.covered(room, args.text, decision):
        return False
    names = {d.name for d in h._references(room, args.text)}
    actual = {n: op for n, op in decision.steps if op.startswith("brightness:")}
    return (
        actual == {n: f"brightness:{v}" for n, v in args.bindings}
        and set(dict(decision.steps)) | set(decision.preserve) == names
        and all(op in ("on", "off") or op.startswith("brightness:") for _, op in decision.steps)
    )


def _review(record, room, args, trace, numeric, opts, revision, check):
    calls = 0

    def replay(rows):
        nonlocal calls
        if calls or rows != [(q["state"], q["question"]) for q in numeric]:
            raise ValueError("unexpected_review_batch")
        calls += 1
        return [p for _, p in trace["votes"]], trace["ms"]

    typed = dict(record, text=args.text)
    key = sha(encoded(typed))
    raw = turn.resolve(room, args.text, [code for code, _ in trace["votes"]])
    result = _pipeline(replay, opts, revision, check)(typed)
    plan = result["plan"]
    if (
        calls != 1
        or result["record"] != key
        or sha(encoded(typed)) != key
        or plan["request_binding"] != turn.binding(room, args.text)
        or plan["schema"] != turn.VERSION
    ):
        raise ValueError("mismatched_numeric_review")
    if not _allowed(room, args, raw, plan):
        plan.update(route="stop", steps=[], preserve=[], abstained="amount_binding_conflict")
        result.update(explicit_preserve=[], withdrawn=[])
    return result


def build(score, opts, revision, check):
    """For verified local components. Ordinary inputs keep the parent receipt verbatim."""
    original = _pipeline(score, opts, revision, check)

    def propose(record):
        start = monotonic_ns()
        source = deepcopy(record)
        room = _input(source)
        text = source["text"]
        args = amounts(room, text)
        if args is None:
            return original(record)
        digest = sha(encoded(source))
        batch, numeric = _questions(room, text, args)
        before = monotonic_ns()
        trace = score_batch(batch, score, turn_review=True)
        after = monotonic_ns()
        result = _review(source, room, args, trace, numeric, opts, revision, check)
        if sha(encoded(source)) != digest or sha(encoded(record)) != digest:
            raise ValueError("changed_amount_request")
        plan = result["plan"]
        inner = plan["request_binding"]
        binding = sha(encoded([VERSION, digest, trace["h"], inner, args.bindings]))
        return dict(
            result,
            trial=VERSION,
            record=digest,
            score_binding=trace["h"],
            review_binding=inner,
            review_ms=(before - start + monotonic_ns() - after) / 1e6,
            plan=dict(plan, request_binding=binding),
        )

    return propose


def digest(parent):
    runtime = {Path(f).name: sha(Path(f).read_bytes()) for f in (__file__, spoken.__file__)}
    return sha(encoded([VERSION, kit.edits._pin(parent), runtime]))


def _verified(model, root, parent, expected):
    if digest(parent) != expected:
        raise ValueError("amount_runtime_mismatch")
    info, receipt, opts, revision, check = kit._checked(model, root, parent)
    if info["mode"] != "advice" or info["device_commands"] != 0 or not info["check_count"]:
        raise ValueError("invalid_amount_parent")
    return dict(info, parent=parent, format=VERSION, digest=expected), receipt, opts, revision, check


def verify(model, root, parent, expected):
    return _verified(model, root, parent, expected)[0]


def load(model, root, parent, expected):
    _, receipt, opts, revision, check = _verified(model, root, parent, expected)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    score = kit.edits.core.contact.base.replay.runtime(model, root / "planner" / "core" / "adapter", receipt)
    return build(score, opts, revision, check)
