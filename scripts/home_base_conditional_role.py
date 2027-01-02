"""Offline, conditional lamp-role scorer. No instruction strings or device I/O.

For two conflicting power votes under a one-lamp intent, independently
estimate membership using the original forward's features. Keep all raw
scores available. The planner and its reviewers consume a separate set of
probabilities; a final decision or a veto is never an input to this model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import home_base_lamp_exclusion as layout
from home_base_prepare import encoded, sha
from home_base_score import score_batch

VERSION = "home.offline.conditional-lamp-role.v1"
POWER = ("on", "off")
CODES = ["status", "on", "off", "preserve", "stop"]


@dataclass(frozen=True)
class Readout:
    binding: str
    faces: tuple[layout.roles.Votes, ...]


def analyze(sets, example, observation):
    """Use the same trained heads as the fixed R1239 agreement comparison."""
    faces = layout.roles.FACES
    if set(sets) != set(faces):
        raise ValueError("missing_role_models")
    frames = layout.frames([example], [observation])
    _, reference = sets[faces[0]]
    opinions = []
    for face in faces:
        models, cfg = sets[face]
        if cfg != dict(reference, face=face):
            raise ValueError("mixed_role_models")
        (vote,) = layout.roles.predict(models, frames, **cfg)
        opinions.append(vote)
    return Readout(example.binding, tuple(opinions))


def _agreement(readout, binding):
    if (
        type(readout) is not Readout
        or readout.binding != binding
        or type(readout.faces) is not tuple
        or len(readout.faces) != len(layout.roles.FACES)
        or any(
            type(v) is not layout.roles.Votes or v.binding != binding or v.position is None
            for v in readout.faces
        )
    ):
        raise ValueError("misbound_role_readout")
    choices = [layout.roles.pick(v) for v in readout.faces]
    # The per-lamp readout is shared, not three independent votes.
    if len({v.members for v in readout.faces}) != 1:
        raise ValueError("inconsistent_member_scores")
    return choices[0] if len(set(choices)) == 1 else None


def _conditional(row, margin):
    """Factor P(power or preserve) into membership and the original on/off ratio."""
    values = list(row)
    on, off, keep = values[1:4]
    power = on + off
    # Membership is negative here. Use a stable sigmoid for the ridge score.
    mass = power + keep
    factor = math.exp(margin)
    preserve = mass / (1 + factor)
    active = preserve * factor
    values[1:4] = [active * (on / power), active * (off / power), preserve]
    return values


def predict(room, text, batch, raw, readout):
    """Return (model result, excluded row or None). All indices here are batch indices."""
    entry = layout.identify(room, text)
    if sha(encoded(batch)) != entry.binding:
        raise ValueError("misbound_role_questions")
    rows = layout.audit.final_state_questions(room, text)
    if any(row["codes"] != CODES for row in rows[1:3]):
        raise ValueError("unsupported_role_codes")
    values, ms = raw
    votes = score_batch(rows, lambda _: raw, turn_review=True)["votes"]
    choice = _agreement(readout, entry.binding)
    codes = [v[0] for v in votes]
    if (
        choice is None
        or (codes[0], codes[-1]) != ("one", "named_now")
        or any(op not in POWER for op in codes[1:3])
    ):
        return raw, None
    target, direction = choice
    if codes[1 + target] != direction:
        return raw, None
    index = 2 - target
    margin = readout.faces[0].members[index - 1]
    result = list(values)
    result[index] = _conditional(values[index], margin)
    candidate = (result, ms)
    check = score_batch(rows, lambda _: candidate, turn_review=True)["votes"]
    if check[index][0] != "preserve":
        # A status or stop option may still dominate. Never promote a power vote.
        return raw, None
    return candidate, index
