"""Local two-endpoint scope experiment. Never send the counterfactuals to a device.

Score one ordered 9B batch, then compare withholding and recovery independently.
Run the site's existing target checks on every plan, including the baseline.
"""

from __future__ import annotations

import time
from copy import deepcopy
from pathlib import Path

import home_base_active_roles as roles
import home_base_role_numbers as numbers
import home_base_target_spans as spans
import home_base_turn as turn
import torch
from home_base_grade import _evaluate
from home_base_prepare import encoded, private_path, sha
from home_base_role_mentor_audit import Trial, compare_scope
from home_base_score import score_batch
from safetensors import safe_open

from ldm import home_base as h
from ldm.home_base_yeelight import _proposal, from_snapshot

VERSION = "home.dual.scope.replay.v1"


def restore(path, *, digest, design, chars, revision=False):
    """Both digests and the decimal vocabulary must come from the trusted training record."""
    path = private_path(Path(path))
    if type(revision) is not bool:
        raise ValueError("invalid_role_mode")
    version = numbers.VERSION + (".revision" if revision else "")
    for key in (digest, design):
        if type(key) is not str or len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("invalid_digest")
    if not set("零一二三四五六七八九").issubset(spans.table(chars)):
        raise ValueError("missing_numeric_coverage")

    def verify():
        if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= 1_600_000:
            raise ValueError("invalid_checkpoint")
        with path.open("rb") as fp:
            raw = fp.read(1_600_001)
        if len(raw) > 1_600_000 or sha(raw) != digest:
            raise ValueError("checkpoint_mismatch")

    verify()
    with torch.random.fork_rng(devices=[]):
        head = roles.RoleHead(chars)
    expected = head.state_dict()
    with safe_open(path, framework="pt", device="cpu") as f:
        if f.metadata() != dict(version=version, design=design, vocab=sha(encoded(chars))):
            raise ValueError("mismatched_role_receipt")
        if set(f.keys()) != expected.keys():
            raise ValueError("invalid_role_layers")
        for k, ref in expected.items():
            t = f.get_tensor(k)
            if t.dtype != ref.dtype or t.shape != ref.shape or not torch.isfinite(t).all().item():
                raise ValueError("invalid_role_weights")
            ref.copy_(t)
    verify()
    head.revision_only = revision
    return head.eval()


def compare(room, text, response, head):
    """Use one local scope score on the validated original request, never a generated rewrite."""
    if getattr(head, "revision_only", False):
        raise ValueError("expected_scope_model")
    batch = turn.questions(room, text)
    base = _evaluate(room, text, batch, response, interface=turn)
    return _compare_checked(room, text, batch, base, response, head)


def _compare_checked(room, text, batch, base, response, head):
    linked = h._references(room, text)
    if (
        len(linked) != 2
        or any(d.kind == "scene" for d in linked)
        or base.route not in ("stop", "write")
        or response["votes"][-1][0] != "named_now"
    ):
        return Trial(base, base, base), None, 0.0
    start = time.perf_counter_ns()
    (scores,) = numbers.predict(head, [numbers.encode(room, text)])
    role = roles.choice(scores)
    elapsed = (time.perf_counter_ns() - start) / 1e6
    if role is None:
        return Trial(base, base, base), scores, elapsed
    return compare_scope(room, text, batch, base, response, role), scores, elapsed


def replay(
    record, score, head, detector, *, paired_channels=False, revision=None, counted=False, level_counts=False
):
    """Use the same private room export and optional omission evidence for every variant."""
    if type(record) is not dict or not {"room", "snapshot", "text"} <= record.keys() <= {
        "room",
        "snapshot",
        "text",
        "registered_rooms",
        "registered_scenes",
    }:
        raise ValueError("invalid_private_input")
    record = deepcopy(record)
    names = record.get("registered_rooms", [])
    scenes = record.get("registered_scenes", [])
    if type(names) is not list or ("registered_rooms" in record and not names) or type(scenes) is not list:
        raise ValueError("invalid_registry")
    room = from_snapshot(record["room"], record["snapshot"], registered_scenes=tuple(scenes))
    text = record["text"]
    if type(counted) is not bool or type(level_counts) is not bool or (level_counts and not counted):
        raise ValueError("invalid_review_mode")
    if counted:
        import home_base_counted_pair as interface

        if level_counts:
            interface = interface.LevelCounts
    else:
        interface = turn
    key = interface.binding(room, text)
    if counted:
        if getattr(head, "revision_only", False):
            raise ValueError("expected_scope_model")
        batch, base, response = interface.score_turn(room, text, score)
        trial, scores, ms = _compare_checked(room, text, batch, base, response, head)
    else:
        response = score_batch(turn.questions(room, text), score, turn_review=True)
        trial, scores, ms = compare(room, text, response, head)
    if key != interface.binding(room, text):
        raise ValueError("input_changed")
    original, recovered, checked = trial.original, trial.recovery, trial.veto
    combined = checked if original.route == "write" else recovered
    variants = {"original": original, "recovery": recovered, "veto": checked, "combined": combined}
    revision_ms = 0.0
    revision_role = None
    if revision is not None:
        if getattr(revision, "revision_only", None) is not True or revision is head:
            raise ValueError("expected_revision_model")
        # "Not a revision" does not mean that the command is cancelled.
        # Keep the recovery-only comparison distinct from the conflict veto.
        variants["agreed_revision"] = original
        conflict = (
            original.route == "write"
            and checked.route == "stop"
            and trial.scope in (roles.FIRST_ONLY, roles.SECOND_ONLY)
        )
        if recovered != original or conflict:
            start = time.perf_counter_ns()
            (rev_scores,) = numbers.predict(revision, [numbers.encode(room, text)])
            revision_role = roles.choice(rev_scores)
            revision_ms = (time.perf_counter_ns() - start) / 1e6
            if revision_role == trial.scope and revision_role in (roles.FIRST_ONLY, roles.SECOND_ONLY):
                variants["agreed_revision"] = recovered
        variants["guarded_revision"] = variants["agreed_revision"]
        if conflict and revision_role == trial.scope:
            # A superseded pair or a different singleton must not be rewritten.
            variants["guarded_revision"] = h.Decision("stop")
    result = {}
    extra = False
    if detector is not None and any(plan.route == "write" for plan in variants.values()):
        (matches,) = detector.predict([spans.encode(room, text)])
        extra = bool(matches)
    for name, plan in variants.items():
        out = _proposal(
            room,
            text,
            plan,
            response["ms"],
            tuple(names),
            interface.VERSION,
            key,
            paired_channels=paired_channels,
        )
        if name == "guarded_revision" and original.route == "write" and plan.route == "stop":
            out["abstained"] = "possible_withdrawn_target"
        if extra and out["route"] == "write":
            out = dict(out, route="stop", steps=[], preserve=[], abstained="possible_unregistered_target")
        result[name] = out
    return dict(
        version=VERSION,
        plans=result,
        scope=trial.scope,
        scope_ms=ms,
        scope_checked=scores is not None,
        detector_present=detector is not None,
        paired_channels=paired_channels,
        revision_scope=revision_role,
        revision_ms=revision_ms,
        executed=False,
    )
