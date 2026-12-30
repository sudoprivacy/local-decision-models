"""Offline two-lamp planner with explicit withdrawal, trained on frozen language features.

One batch holds the unabridged request in all three questions. The proposal
requires both decoders to agree, including the identity of a retracted item.
No dispatch, authentication, appointment creation or state mutation here.
"""

from dataclasses import dataclass
from hashlib import sha256

import home_base_native_replay as replay
import home_base_pair_parallel as pair
import home_base_parallel_readout as ridge
import torch
from safetensors.torch import load, save

from ldm import home_base as home
from ldm.home_base_yeelight import _proposal

VERSION = "home.offline.pair-edits.v1"
GOALS = ridge.GOALS + ("withdraw",)
POSITIONS = ("neither", "first", "second")
PLANS = pair.letter.PLANS + tuple(
    item for op in ("on", "off") for item in (("withdraw", op), (op, "withdraw"))
)
_HEADS = {"scope": pair.ROUTES, "joint": GOALS, "position": POSITIONS, "remaining": ridge.GOALS}
_FIELDS = ("center", "weight", "offset")


@dataclass(frozen=True)
class Alternatives:
    scope: str | None
    joint: tuple | None
    split: tuple | None

    def __post_init__(self):
        if self.scope is not None and self.scope not in pair.ROUTES:
            raise ValueError("invalid_edit_scope")
        for goals in (self.joint, self.split):
            if goals is not None and goals not in PLANS:
                raise ValueError("invalid_edit_targets")

    def agreed(self):
        if self.scope != "now":
            return self.scope
        return self.joint if self.joint == self.split else None


def _decode(scope, combined, position, remaining):
    # The predicted position can remove one action, never invent the other one.
    if position == "first":
        remaining = ("withdraw", remaining[1])
    elif position == "second":
        remaining = (remaining[0], "withdraw")
    elif position != "neither":
        remaining = None
    return Alternatives(
        scope, combined if combined in PLANS else None, remaining if remaining in PLANS else None
    )


@dataclass(frozen=True, repr=False)
class Model:
    contract: str
    scope: ridge.Head
    joint: ridge.Head
    position: ridge.Head
    remaining: ridge.Head

    def __post_init__(self):
        ridge._pin(self.contract)
        for name, options in _HEADS.items():
            head = getattr(self, name)
            if (
                type(head) is not ridge.Head
                or head.offset.numel() != len(options)
                or head.center.shape != self.scope.center.shape
            ):
                raise ValueError("invalid_edit_heads")

    def predict(self, features, *, contract):
        if ridge._pin(contract) != self.contract:
            raise ValueError("wrong_edit_contract")
        x = ridge._inputs(features, ridge.linear.MAX_ROWS)
        if x.size(2) != self.scope.center.numel():
            raise ValueError("wrong_edit_feature_width")

        def select(name, rows):
            scores = getattr(self, name)._scores(rows)
            return ridge._select(scores, _HEADS[name])

        def targets(name):
            values = select(name, x[:, 1:].flatten(0, 1))
            return zip(values, values, strict=True)

        return [
            _decode(*v)
            for v in zip(
                select("scope", x[:, 0]),
                targets("joint"),
                select("position", x[:, 1:].mean(1)),
                targets("remaining"),
                strict=True,
            )
        ]


def fit(features, labels, *, contract):
    """Only the scope classifier sees rows outside immediate power control."""
    if torch.get_num_threads() != 1:
        raise ValueError("single_cpu_thread_required")
    ridge._pin(contract)
    x = ridge._inputs(features, ridge.linear.MAX_TRAIN)
    if type(labels) not in (list, tuple) or len(labels) != len(x):
        raise ValueError("incomplete_edit_training")
    indices, scopes, goals, positions = [], [], [], []
    for i, row in enumerate(labels):
        if type(row) not in (tuple, list) or len(row) != 3 or row[0] not in pair.ROUTES:
            raise ValueError("invalid_edit_label")
        scopes.append(row[0])
        group = tuple(row[1:])
        if row[0] != "now":
            if group != (None, None):
                raise ValueError("unexpected_edit_label")
            continue
        if group not in PLANS:
            raise ValueError("invalid_edit_label")
        indices.append(i)
        goals.extend(group)
        positions.append(POSITIONS[1 + group.index("withdraw")] if "withdraw" in group else "neither")
    if len(goals) > ridge.linear.MAX_TRAIN:
        raise ValueError("too_many_edit_targets")
    active = x[indices, 1:]
    flat = active.flatten(0, 1)
    valid = [i for i, goal in enumerate(goals) if goal != "withdraw"]
    return Model(
        contract,
        ridge._fit(x[:, 0], scopes, pair.ROUTES),
        ridge._fit(flat, goals, GOALS),
        ridge._fit(active.mean(1), positions, POSITIONS),
        ridge._fit(flat[valid], [goals[i] for i in valid], ridge.GOALS),
    )


def pack(model):
    if type(model) is not Model:
        raise ValueError("expected_edit_model")
    tensors = {
        name + "." + key: getattr(getattr(model, name), key).contiguous()
        for name in _HEADS
        for key in _FIELDS
    }
    tensors["contract"] = torch.tensor(list(bytes.fromhex(model.contract)), dtype=torch.uint8)
    return save(tensors)


def restore(data, *, digest, contract):
    """Callers pin the complete archive and feature contract outside the file."""
    if (
        type(data) is not bytes
        or not 0 < len(data) <= 4 * 1024 * 1024
        or sha256(data).hexdigest() != ridge._pin(digest)
    ):
        raise ValueError("wrong_edit_archive")
    state = load(data)
    required = {name + "." + key for name in _HEADS for key in _FIELDS}
    if set(state) != required | {"contract"}:
        raise ValueError("wrong_edit_keys")
    binding = state["contract"]
    if (
        binding.dtype != torch.uint8
        or binding.shape != (32,)
        or bytes(binding.tolist()).hex() != ridge._pin(contract)
    ):
        raise ValueError("wrong_edit_contract")
    return Model(contract, *[ridge.Head(*(state[name + "." + key] for key in _FIELDS)) for name in _HEADS])


def _preview(room, text, selected, cost, registered_rooms):
    devices, _ = pair.letter.inputs(room, text)
    if selected in PLANS:
        states = ["preserve" if s == "withdraw" else s for s in selected]
        count = "one" if "preserve" in states else "pair"
        decision = home.resolve(room, text, [count, *states])
    elif selected in (None, "stop", "mentor", "other"):
        # This probe cannot perform a read or plan a mixed-attribute request.
        decision = home.Decision("mentor" if selected == "mentor" else "stop")
    else:
        raise ValueError("invalid_edit_proposal")
    questions = pair.questions(room, text, shifted=False)
    binding = pair.letter.binding([VERSION, home.digest(room, text), questions, list(registered_rooms)])
    plan = _proposal(room, text, decision, cost, registered_rooms, VERSION, binding)
    explicit, withdrawn = [], []
    if plan["route"] == "write":
        for dev, state in zip(devices, selected, strict=True):
            if state == "preserve":
                explicit.append(dev.name)
            elif state == "withdraw":
                withdrawn.append(dev.name)
    if plan["preserve"] != explicit + withdrawn:
        raise ValueError("inconsistent_edit_protection")
    return dict(plan=plan, explicit_preserve=explicit, withdrawn=withdrawn)


def preview(room, text, record, model, *, contract, registered_rooms=()):
    """Use only a verified offline record. A non-power outcome cannot become a command."""
    if type(model) is not Model or type(registered_rooms) not in (tuple, list):
        raise ValueError("invalid_edit_preview")
    _, x = replay.checked(room, text, record, width=model.scope.center.numel())
    selected = model.predict(x.unsqueeze(0), contract=contract)[0].agreed()
    return _preview(room, text, selected, record["scores"][0]["ms"], tuple(registered_rooms))
