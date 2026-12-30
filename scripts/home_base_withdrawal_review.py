"""Review the user's final intent alongside an offline planner result.

A cancelled request is not an instruction to preserve a particular state. Both
must still be protected from change. Never edit a step, remove a protection
from the planner, submit an action, or promote a withheld proposal.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from time import monotonic_ns

import home_base_active_roles as roles
import home_base_role_numbers as numbers
import home_base_turn as turn
import torch
from home_base_channel_referee import _input
from home_base_channel_review import _decision
from home_base_contact_preview import SCOPE_VERSION
from home_base_prepare import encoded, private_path, sha
from safetensors import safe_open

from ldm import home_base as h

VERSION = "home.lamp.withdrawal.review.v1"
KIND_VERSION = "home.lamp.edit.kind.v1"
DIRECTION_VERSION = "home.lamp.shared.direction.v1"
PREVIEW_VERSION = "home.offline.withdrawal-preview.v2"
NONE, RETRACT_FIRST, RETRACT_SECOND, OTHER = range(4)
BOTH_ACTIONS, KEEP_ONE, RETRACT_ONE, INACTIVE = range(4)
SHARED_ON, SHARED_OFF, MIXED, UNSET = range(4)


@dataclass(frozen=True, repr=False)
class Interpretation:
    """Guarded is the original proposal or a full stop. Intent is for analysis."""

    guarded: h.Decision
    intent: h.Decision
    withdrawn: tuple[str, ...]


def restore(path, *, digest, design, chars, version=VERSION):
    """Load only verified CPU weights for this label space, never an active-mask head."""
    path = private_path(Path(path))
    if version not in (VERSION, KIND_VERSION, DIRECTION_VERSION):
        raise ValueError("unknown_withdrawal_version")
    for key in (digest, design):
        if type(key) is not str or len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("invalid_withdrawal_digest")

    def verify():
        if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= 1_600_000:
            raise ValueError("invalid_withdrawal_file")
        if sha(path.read_bytes()) != digest:
            raise ValueError("withdrawal_weight_mismatch")

    verify()
    with torch.random.fork_rng(devices=[]):
        model = roles.RoleHead(chars)
    state = model.state_dict()
    with safe_open(path, framework="pt", device="cpu") as f:
        if f.metadata() != dict(version=version, design=design, vocab=sha(encoded(chars))):
            raise ValueError("wrong_withdrawal_metadata")
        if set(f.keys()) != set(state):
            raise ValueError("invalid_withdrawal_layers")
        for key, ref in state.items():
            t = f.get_tensor(key)
            if t.dtype != ref.dtype or t.shape != ref.shape or not torch.isfinite(t).all().item():
                raise ValueError("invalid_withdrawal_weights")
            state[key] = t
        model.load_state_dict(state)
    verify()
    model.withdrawal_design = design
    model.withdrawal_version = version
    return model.eval()


def _candidate(room, text, plan, *, include_pairs=False):
    shape = (len(plan.steps), len(plan.preserve))
    if plan.route != "write" or not (shape == (1, 1) or include_pairs and shape == (2, 0)):
        return None
    if any(op not in ("on", "off") for _, op in plan.steps):
        return None
    spans = h._reference_spans(room.devices, text)
    if len(spans) != 2 or any(obj.kind != "lamp" for _, _, obj in spans):
        return None
    names = tuple(d.name for _, _, d in spans)
    if len(set(names)) != 2 or set(dict(plan.steps)).union(plan.preserve) != set(names):
        return None
    if any(
        set(q["codes"]) != {"status", "on", "off", "preserve", "stop"}
        for q in turn.questions(room, text)[1:-1]
    ):
        return None
    return names


def _check(panel, version):
    if (
        type(panel) is not tuple
        or len(panel) != 3
        or any(
            type(m) is not roles.RoleHead
            or m.training
            or not getattr(m, "withdrawal_design", None)
            or getattr(m, "withdrawal_version", None) != version
            for m in panel
        )
    ):
        raise ValueError("expected_withdrawal_panel")
    for a, b in combinations(panel, 2):
        if a.withdrawal_design == b.withdrawal_design or (
            a.lookup == b.lookup
            and all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters(), strict=True))
        ):
            raise ValueError("duplicate_withdrawal_reviewer")


def _unanimous(panel, row):
    votes = [roles.choice(net.predict([row])[0]) for net in panel]
    return votes[0] if len(set(votes)) == 1 else None


def build(panel, *, kind_panel=None, direction_panel=None):
    """Use the optional controls for ablations. A conflict can only veto the whole draft."""
    _check(panel, VERSION)
    if kind_panel is not None:
        _check(kind_panel, KIND_VERSION)
    if direction_panel is not None:
        _check(direction_panel, DIRECTION_VERSION)
        if kind_panel is None:
            raise ValueError("expected_withdrawal_panel")

    def interpret(record, result):
        room = _input(record)
        text = record["text"]
        plan = result["plan"]
        if (
            result["trial"] != SCOPE_VERSION
            or result["record"] != sha(encoded(record))
            or plan["request_binding"] != turn.binding(room, text)
            or plan["schema"] != turn.VERSION
        ):
            raise ValueError("mismatched_withdrawal_source")
        guarded = _decision(plan)
        same = Interpretation(guarded, guarded, ())
        names = _candidate(room, text, guarded, include_pairs=kind_panel is not None)
        if names is None:
            return same
        row = numbers.encode(room, text)
        if kind_panel is not None:
            kind = _unanimous(kind_panel, row)
            conflict = kind == INACTIVE or (len(guarded.steps) == 2 and kind in (KEEP_ONE, RETRACT_ONE))
            if direction_panel is not None and not conflict:
                direction = _unanimous(direction_panel, row)
                if direction in (SHARED_ON, SHARED_OFF):
                    expected = "on" if direction == SHARED_ON else "off"
                    conflict = any(operation != expected for _, operation in guarded.steps)
            if conflict:
                stopped = h.Decision("stop")
                return Interpretation(stopped, stopped, ())
            if kind != RETRACT_ONE or len(guarded.steps) != 1:
                return same
        wanted = (RETRACT_FIRST, RETRACT_SECOND)[names.index(guarded.preserve[0])]
        order = _unanimous(panel, row)
        if order != wanted:
            # In the full review, all kind voters have already said "withdraw one".
            # The draft must not operate on the unanimously withdrawn lamp.
            if kind_panel is not None and order in (RETRACT_FIRST, RETRACT_SECOND):
                stopped = h.Decision("stop")
                return Interpretation(stopped, stopped, ())
            return same
        intent = h.Decision(guarded.route, guarded.steps)
        return Interpretation(guarded, intent, guarded.preserve)

    return interpret


def protect(submit, panel, *, kind_panel, direction_panel):
    """Wrap one verified offline call. Only the guarded plan contains operations."""
    if kind_panel is None or direction_panel is None:
        raise ValueError("expected_withdrawal_panel")
    interpret = build(panel, kind_panel=kind_panel, direction_panel=direction_panel)

    def propose(record):
        source = deepcopy(record)
        before = sha(encoded(record))
        result = submit(source)
        start = monotonic_ns()
        if sha(encoded(source)) != before or sha(encoded(record)) != before:
            raise ValueError("changed_withdrawal_input")
        view = interpret(record, result)
        plan = deepcopy(result["plan"])
        if view.guarded != _decision(plan):
            if view.guarded != h.Decision("stop"):
                raise ValueError("unexpected_withdrawal_replacement")
            plan.update(route="stop", steps=[], preserve=[], abstained="withdrawal_conflict")
        if (
            view.guarded.steps != view.intent.steps
            or view.guarded.route != view.intent.route
            or view.guarded.preserve != view.intent.preserve + view.withdrawn
        ):
            raise ValueError("inconsistent_withdrawal_protection")
        return dict(
            result,
            trial=PREVIEW_VERSION,
            plan=plan,
            explicit_preserve=list(view.intent.preserve),
            withdrawn=list(view.withdrawn),
            review_ms=result["review_ms"] + (monotonic_ns() - start) / 1e6,
        )

    return propose
