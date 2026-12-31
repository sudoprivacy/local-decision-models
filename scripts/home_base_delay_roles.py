"""Learn one relative power plan from a frozen home's existing question batch.

Offline comparison only. No planner overrides, clock, device, or service calls.
The model distinguishes eligibility, direction, and which mentioned lamp to
change. The local binder is solely responsible for names and exact seconds.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import home_base_features as features
import home_base_readout as ridge
import home_base_turn as turns
import torch
from home_base_prepare import encoded, sha
from home_base_score import score_batch

from ldm import home_base as home

VERSION = "home.relative.roles.v1"
FACES = ("intent", "review", "joint")
HEADS = ("eligible", "power", "position", "member")


@dataclass(frozen=True, repr=False)
class Frame:
    binding: str
    names: tuple[str, ...]
    hidden: torch.Tensor


@dataclass(frozen=True, repr=False)
class Label:
    binding: str
    target: str
    action: str
    preserve: tuple[str, ...] = ()


@dataclass(frozen=True, repr=False)
class Votes:
    binding: str
    eligible: float
    power: float
    position: float | None
    members: tuple[float, ...]


def contract(parent, training, face, head):
    if (
        face not in FACES
        or head not in HEADS
        or any(
            type(value) is not str or not re.fullmatch("[0-9a-f]{64}", value) for value in (parent, training)
        )
    ):
        raise ValueError("invalid_delay_contract")
    return sha(encoded([VERSION, parent, training, face, head]))


def _layout(room, text):
    batch = turns.questions(room, text)
    refs = home._references(room, text)
    if not 1 <= len(refs) <= 2 or any(x.kind != "lamp" for x in refs):
        raise ValueError("unsupported_relative_targets")
    names = tuple(x.name for x in refs)
    if tuple(q["state"]["指定对象"] for q in batch[1:-1]) != names:
        raise ValueError("inconsistent_role_order")
    return batch, names


def collect(room, text, head, score):
    """Capture the unchanged intent, one or two roles, then review in one forward."""
    batch, names = _layout(room, text)
    binding = turns.binding(room, text)
    sizes = tuple(len(q["codes"]) for q in batch)
    sample = []

    def copy(module, args):
        if module is not head or sample:
            raise ValueError("repeated_role_batch")
        sample.append(features._capture(head, args, sizes))

    handle = head.register_forward_pre_hook(copy)
    try:
        scores = score_batch(batch, score, turn_review=True)
    finally:
        handle.remove()
    if len(sample) != 1 or binding != turns.binding(room, text):
        raise ValueError("missing_or_changed_role_batch")
    return Frame(binding, names, sample[0]), scores


def _matrix(frames, face):
    if not frames or face not in FACES:
        raise ValueError("invalid_role_frames")
    for r in frames:
        if (
            type(r) is not Frame
            or type(r.binding) is not str
            or not re.fullmatch("[0-9a-f]{64}", r.binding)
            or type(r.names) is not tuple
            or not 1 <= len(r.names) <= 2
            or any(type(v) is not str or not v.strip() for v in r.names)
            or len(set(r.names)) != len(r.names)
            or not isinstance(r.hidden, torch.Tensor)
            or r.hidden.ndim != 2
            or r.hidden.shape != (len(r.names) + 2, frames[0].hidden.shape[-1])
            or r.hidden.device.type != "cpu"
            or not r.hidden.is_floating_point()
            or r.hidden.layout != torch.strided
            or not r.hidden.isfinite().all().item()
        ):
            raise ValueError("invalid_role_frame")
    first = torch.stack([f.hidden[0] for f in frames])
    last = torch.stack([f.hidden[-1] for f in frames])
    if face == "joint":
        return torch.cat((first, last), dim=1)
    return first if face == "intent" else last


def training_digest(frames, labels):
    return sha(
        encoded(
            [
                [r.binding, r.names, label.target, label.action, label.preserve]
                for r, label in zip(frames, labels, strict=True)
            ]
        )
    )


def train(frames, labels, *, parent, training, face):
    """One whole-turn gate and independently fitted roles on complete positives."""
    if len(labels) != len(frames) or len(frames) > ridge.MAX_TRAIN:
        raise ValueError("invalid_role_training")
    matrix = _matrix(frames, face)
    if len({r.binding for r in frames}) != len(frames):
        raise ValueError("duplicate_role_training")
    yes, two = [], []
    for i, (frame, label) in enumerate(zip(frames, labels, strict=True)):
        if (
            type(label) is not Label
            or label.binding != frame.binding
            or type(label.preserve) is not tuple
            or type(label.target) is not str
            or type(label.action) is not str
        ):
            raise ValueError("misbound_role_label")
        if label.action == "decline" and not label.target and not label.preserve:
            continue
        if (
            label.action not in ("on", "off")
            or label.target not in frame.names
            or label.preserve != tuple(n for n in frame.names if n != label.target)
        ):
            raise ValueError("invalid_delay_roles")
        yes.append(i)
        if len(frame.names) == 2:
            two.append(i)
    if not yes or not two:
        raise ValueError("missing_role_training")
    if training_digest(frames, labels) != training:
        raise ValueError("wrong_delay_training_digest")

    def fit(head, x, y):
        return ridge.fit(x, y, contract=contract(parent, training, face, head))

    return {
        "eligible": fit("eligible", matrix, [int(label.action != "decline") for label in labels]),
        "power": fit("power", matrix[yes], [int(labels[i].action == "on") for i in yes]),
        "position": fit("position", matrix[two], [int(labels[i].target == frames[i].names[0]) for i in two]),
        "member": fit(
            "member",
            torch.cat([frames[i].hidden[1:-1] for i in two]),
            [int(name == labels[i].target) for i in two for name in frames[i].names],
        ),
    }


def predict(models, frames, *, parent, training, face):
    x = _matrix(frames, face)
    if set(models) != set(HEADS):
        raise ValueError("missing_role_weights")

    def margins(key, matrix):
        return models[key].margins(matrix, contract(parent, training, face, key))

    eligible = margins("eligible", x)
    power = margins("power", x)
    two = [i for i, f in enumerate(frames) if len(f.names) == 2]
    both = {}
    if two:
        pos = margins("position", x[two])
        member = margins("member", torch.cat([frames[i].hidden[1:-1] for i in two]))
        both = {i: (pos[j], tuple(member[2 * j : 2 * j + 2])) for j, i in enumerate(two)}
    return [Votes(f.binding, eligible[i], power[i], *both.get(i, (None, ()))) for i, f in enumerate(frames)]


def pick(vote, *, target_rule="agree"):
    """Return a target position and direction, or no proposal. No fallback."""
    if type(vote) is not Votes or target_rule not in ("agree", "position", "member"):
        raise ValueError("invalid_role_vote")
    if type(vote.members) is not tuple or (len(vote.members), vote.position is None) not in (
        (0, True),
        (2, False),
    ):
        raise ValueError("missing_role_vote")
    scores = [vote.eligible, vote.power, *vote.members]
    if vote.position is not None:
        scores.append(vote.position)
    if any(type(x) is not float or not math.isfinite(x) for x in scores):
        raise ValueError("invalid_role_margin")
    if vote.eligible <= 0 or vote.power == 0:
        return None
    direction = "on" if vote.power > 0 else "off"
    if vote.position is None:
        return 0, direction
    position = None if vote.position == 0 else int(vote.position < 0)
    left, right = vote.members
    member = 0 if left > 0 > right else 1 if right > 0 > left else None
    if target_rule == "agree" and position != member:
        return None
    target = member if target_rule == "member" else position
    return None if target is None else (target, direction)


def seconds(room, text):
    """Resolve a single exact relative duration, excluding device label digits."""
    from ldm.mentor import preview

    home._text(text, 300)
    pieces = []
    cursor = 0
    for start, end, _ in home._reference_spans(room.devices, text):
        pieces.append(text[cursor:start])
        cursor = end
    pieces.append(text[cursor:])
    residual = " ".join(pieces)
    # Prefer the longest registered name before checking for an unknown
    # continuation. Do not parse the digits of an unknown lamp as a duration.
    if any(d.name[-1].isdecimal() and re.search(re.escape(d.name) + r"\d", residual) for d in room.devices):
        return None
    try:
        clean = preview._local_amount_text(residual, lamps=())
    except preview.Rejected:
        return None
    amounts = list(preview._AMOUNTS.finditer(clean))
    if len(amounts) != 1 or amounts[0][2] not in ("秒", "分钟"):
        return None
    match = amounts[0]
    left, right = clean[: match.start()], clean[match.end() :]
    if (
        re.search(r"[\d%％]|秒|分钟|小时|刻钟|钟头|点钟", left + " " + right)
        or re.search(
            r"[零〇一二两三四五六七八九十百千万几半]+\s*(?:点|分|天|日|周|月|年|时|刻|度|成)",
            left + " " + right,
        )
        or re.search(r"[零〇一二两三四五六七八九十百千万几多半负点第约.＋+－−-]\s*$", left)
        or re.match(r"\s*钟?(?:半|多|余|左右)", right)
    ):
        return None
    value = int(match[1]) * (60 if match[2] == "分钟" else 1)
    return value if 1 <= value <= 86400 else None


def advice(room, text, vote, *, registered_rooms, target_rule="agree", member_actions=None):
    """Offline typed proposal only. Never convert an incomplete delay to immediate power."""
    from ldm.home_base_scope import target_conflict
    from ldm.mentor.privacy import Plan, Step

    _, names = _layout(room, text)
    if (
        type(vote) is not Votes
        or vote.binding != turns.binding(room, text)
        or (vote.position is None) != (len(names) == 1)
    ):
        raise ValueError("wrong_delay_binding")
    choice = pick(vote, target_rule=target_rule)
    amount = seconds(room, text)
    if choice is None or amount is None:
        return None
    index, op = choice
    # Paired diagnostic only. Read the original model's per-device answers
    # from this same batch. Never infer a direction from a tied answer, or
    # drop a second action to make it fit a one-step proposal.
    if member_actions is not None:
        if type(member_actions) is not tuple or len(member_actions) != len(names):
            raise ValueError("wrong_member_count")
        if member_actions[index] not in ("on", "off") or any(
            action != "preserve" for i, action in enumerate(member_actions) if i != index
        ):
            return None
        op = member_actions[index]
    target = names[index]
    held = tuple(n for n in names if n != target)
    check = home.Decision("write", ((target, op),), held)
    if target_conflict(room, text, check, registered_rooms):
        return None
    return Plan((Step(target, "delay_" + op, amount),), frozenset(held))
