"""Paired offline comparison of two scope models for preserved channels.

Only compare complete, previously blocked proposals. Never recover part of a
request, choose an operation by label or emit a dispatchable plan.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import home_base_channel_review as review
import home_base_turn as turn
from home_base_mixed_intent import _statistics
from home_base_prepare import encoded, private_path, sha
from home_base_role_replay import compare, restore

from ldm import home_base as h
from ldm.home_base_scope import target_conflict
from ldm.home_base_yeelight import from_snapshot

VERSION = "home.offline.channel-referee.v1"


def load(directory, digest, kit_digest):
    """Pin the separate local scope model to the entire trusted original kit."""
    folder = private_path(Path(directory))
    path = folder / "referee.json"
    if (
        folder.is_symlink()
        or path.is_symlink()
        or not path.is_file()
        or not 0 < path.stat().st_size <= 100_000
    ):
        raise ValueError("invalid_referee_manifest")
    data = path.read_bytes()
    if sha(data) != digest:
        raise ValueError("referee_digest_mismatch")
    spec = json.loads(data)
    if (
        type(spec) is not dict
        or set(spec) != {"version", "kit", "design", "ckpt", "chars"}
        or spec["version"] != VERSION
        or type(kit_digest) is not str
        or len(kit_digest) != 64
        or any(c not in "0123456789abcdef" for c in kit_digest)
        or spec["kit"] != kit_digest
        or type(spec["chars"]) is not list
        or encoded(spec) != data
    ):
        raise ValueError("invalid_referee_manifest")
    return restore(
        folder / "head.safetensors",
        digest=spec["ckpt"],
        design=spec["design"],
        chars=tuple(spec["chars"]),
    )


def _match(room, text, trace, arms, referee):
    """A fresh role model must agree with the raw plan on its own."""
    blocked = arms["base"]
    raw = arms["bound"]
    if blocked == raw:
        return blocked
    if (
        blocked != h.Decision("stop")
        or raw.route != "write"
        or len(raw.steps) != 1
        or len(raw.preserve) != 1
        or raw.steps[0][0] == raw.preserve[0]
    ):
        raise ValueError("unexpected_channel_review")
    scope, scores, _ = compare(room, text, trace, referee)
    if scope.original != raw:
        raise ValueError("inconsistent_channel_votes")
    if scores is not None and scope.check_write and scope.scope in (1, 2) and scope.veto == raw:
        return raw
    return blocked


def _input(record):
    required = {"room", "snapshot", "registered_rooms", "text"}
    if type(record) is not dict or not required <= record.keys() <= required | {"registered_scenes"}:
        raise ValueError("expected_local_room_export")
    names = record["registered_rooms"]
    scenes = record.get("registered_scenes", [])
    if type(names) is not list or not names or type(scenes) is not list:
        raise ValueError("expected_site_registry")
    room = from_snapshot(record["room"], record["snapshot"], registered_scenes=tuple(scenes))
    target_conflict(room, "", h.Decision("stop"), tuple(names))
    turn.binding(room, record["text"])
    return room


def _pair(record, trace, heads, referee):
    room = _input(record)
    key, arms = review._replay(record, trace, heads)
    candidate = _match(room, record["text"], trace, arms, referee)
    return key, arms["agreed"], candidate, arms["bound"] != arms["base"]


def audit(rows, heads, referee):
    """Accept (room export, expected decision, frozen trace) triples, return counts only.

    Caller checks the provenance of the batch and both model receipts.
    All proposals share the same 9B score table. The original checks still
    apply outside the narrowly defined channel-attribution comparison.
    """
    if getattr(referee, "revision_only", False) or referee is None:
        raise ValueError("expected_scope_model")
    seen = set()
    counts = {}
    for record, expected, trace in rows:
        if type(expected) is not h.Decision:
            raise ValueError("expected_private_answer")
        key, prior, candidate, eligible = _pair(record, trace, heads, referee)
        if key in seen:
            raise ValueError("duplicate_channel_case")
        seen.add(key)
        groups = ["all", "route." + expected.route]
        if eligible:
            groups.append("reviewed")
        for group in groups:
            _statistics(counts.setdefault(group, Counter()), expected, prior, candidate)
    if not seen:
        raise ValueError("empty_channel_review")
    return {k: dict(v) for k, v in counts.items()}
