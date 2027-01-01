"""Non-dispatching two-lamp planner for the pinned local 9B feature interface.

The caller supplies the verified backbone, the exact four-name question order
and a private digest. The checkpoint contains neither training examples nor
room state. There is no fallback model and no access to an employee account.
"""

from dataclasses import dataclass
from math import isfinite
from re import fullmatch

import torch
from home_base_features import _capture
from home_base_lamp_context import CONTEXTS
from home_base_lamp_mention_train import Readouts, _design, _features
from home_base_lamp_mentions import ROLES, questions
from home_base_lamp_turn import Turn
from home_base_lamp_turn_plan import advise, binding
from home_base_prepare import encoded, sha
from home_base_readout import MAX_WIDTH
from safetensors.torch import load, save

VERSION = "home.lamp.pair.offline.v1"


def _contract(parent, catalog):
    if type(parent) is not str or not fullmatch("[0-9a-f]{64}", parent):
        raise ValueError("invalid_parent")
    # Include both the question template and the actual catalog order. Only
    # the digest is stored, never the aliases or a real user utterance.
    template = questions("contract", catalog)
    body = encoded([VERSION, parent, template, ROLES, CONTEXTS])
    return torch.tensor(list(bytes.fromhex(sha(body))), dtype=torch.uint8)


def _validate(state, contract):
    center = state.get("center")
    if not isinstance(center, torch.Tensor) or center.ndim != 1 or not 1 <= center.numel() <= MAX_WIDTH:
        raise ValueError("invalid_width")
    width = center.numel()
    shapes = {"center": (width,)}
    for name, n, separate in (
        ("membership", 2, False),
        ("role", len(ROLES) - 1, False),
        ("purpose", len(CONTEXTS), True),
        ("immediate", 2, True),
    ):
        if separate:
            shapes[name + ".center"] = (width,)
        shapes[name + ".weight"] = (width if separate else 2 * width, n)
        shapes[name + ".bias"] = (n,)
    if (
        set(state) != set(shapes) | {"contract"}
        or state["contract"].dtype != torch.uint8
        or not torch.equal(state["contract"], contract)
    ):
        raise ValueError("wrong_lamp_contract")
    for key, shape in shapes.items():
        value = state[key]
        if (
            not isinstance(value, torch.Tensor)
            or value.layout != torch.strided
            or value.device.type != "cpu"
            or value.dtype != torch.float64
            or value.shape != shape
            or not value.isfinite().all().item()
        ):
            raise ValueError("invalid_lamp_weights")


def serialize(lamps, turn, *, parent, catalog):
    """Keep only the four fitted heads needed for split prediction."""
    if type(lamps) is not Readouts or type(turn) is not Turn:
        raise ValueError("wrong_readouts")
    contract = _contract(parent, catalog)
    state = {"contract": contract, "center": lamps.center}
    for name, head in (
        ("membership", lamps.membership),
        ("role", lamps.purpose),
        ("purpose", turn.purpose),
        ("immediate", turn.immediate),
    ):
        fields = ("center", "weight", "bias") if name in ("purpose", "immediate") else ("weight", "bias")
        for key, value in zip(fields, head, strict=True):
            state[name + "." + key] = value
    _validate(state, contract)
    return save({k: t.detach().clone().contiguous() for k, t in state.items()})


def _choose(design, head):
    scores = design @ head[0] + head[1]
    if not scores.isfinite().all().item():
        raise ValueError("nonfinite_lamp_role")
    tied = (scores == scores.max(dim=1, keepdim=True).values).sum(dim=1) != 1
    return scores.argmax(dim=1).masked_fill(tied, -1)


@dataclass(frozen=True, repr=False)
class Planner:
    catalog: tuple
    center: torch.Tensor
    membership: tuple
    role: tuple
    turn: Turn

    def _decode(self, room, text, values, elapsed, pin, registered_rooms):
        if not isinstance(values, torch.Tensor) or values.shape != (4, len(self.center)):
            raise ValueError("wrong_lamp_batch")
        batch = values.unsqueeze(0)
        design = _design(_features(batch, len(self.center)), self.center)
        named = _choose(design, self.membership)
        roles = _choose(design, self.role)
        _, _, now = self.turn.predict(batch)
        # An exact tie is inconclusive even when argmax would pick preserve.
        uncertain = (named < 0) | ((named == 1) & (roles < 0))
        allowed = bool(now.item()) and not bool(uncertain.any().item())
        predicted = tuple((named * (roles + 1)).tolist()) if allowed else (0,) * 4
        return advise(
            room,
            text,
            self.catalog,
            predicted,
            now=allowed,
            expected_binding=pin,
            elapsed_ms=elapsed,
            registered_rooms=registered_rooms,
        )

    @torch.inference_mode()
    def propose(self, room, text, *, head, score, registered_rooms=()):
        """Ask all lamps once on a dedicated, serial inference engine."""
        pin = binding(room, text, self.catalog)
        batch = questions(text, self.catalog)
        seen = []

        def read(module, args):
            if seen or module is not head:
                raise ValueError("multiple_lamp_forwards")
            seen.append(_capture(head, args, (len(ROLES),) * 4))

        hook = head.register_forward_pre_hook(read)
        try:
            results, elapsed = score(batch)
        finally:
            hook.remove()
        if (
            len(seen) != 1
            or len(results) != 4
            or type(elapsed) not in (int, float)
            or not isfinite(elapsed)
            or elapsed < 0
        ):
            raise ValueError("invalid_lamp_forward")
        return self._decode(room, text, seen[0], elapsed, pin, registered_rooms)


def restore(raw, digest, *, parent, catalog):
    if type(raw) is not bytes or not 0 < len(raw) <= 2_000_000 or sha(raw) != digest:
        raise ValueError("wrong_lamp_digest")
    state = load(raw)
    _validate(state, _contract(parent, catalog))

    def head(name, *, center=False):
        fields = ("center", "weight", "bias") if center else ("weight", "bias")
        return tuple(state[name + "." + field] for field in fields)

    turn = Turn(head("purpose", center=True), head("immediate", center=True))
    return Planner(catalog, state["center"], head("membership"), head("role"), turn)
