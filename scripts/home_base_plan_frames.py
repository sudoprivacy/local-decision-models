"""Same-forward capture for offline room planning, including non-light devices.

Do not pass training labels to this module. A recording has no device or user
authority. Keep the private activations outside repositories and API results.
"""

from __future__ import annotations

from dataclasses import dataclass

import home_base_features as features
import home_base_pair_review as pair
import home_base_release_audit as audit
import home_base_turn as turn
from home_base_prepare import _key, encoded, sha
from home_base_score import score_batch

from ldm import home_base as home

VERSION = "home.offline.plan-frames.v1"


@dataclass(frozen=True, repr=False)
class Frame:
    binding: str
    catalog: str
    family: str
    names: tuple[str, ...]
    kinds: tuple[str, ...]
    choices: tuple[tuple[str, ...], ...]


def questions(room, text):
    """Retain the original scoring layout, including both whole-turn questions."""
    if type(room) is not home.Room:
        raise ValueError("invalid_frame_room")
    home._text(text, 300)
    spans = home._reference_spans(room.devices, text)
    names = tuple(d.name for _, _, d in spans)
    if len(names) not in (1, 2) or len(names) != len(set(names)):
        raise ValueError("unsupported_frame_references")
    kinds = tuple(d.kind for _, _, d in spans)
    if kinds != ("lamp", "lamp"):
        return turn.questions(room, text)
    rows = audit.final_state_questions(room, text)
    batch = pair._context([(r["state"], r["question"]) for r in rows], room, text)
    return [dict(state=s, question=q, codes=r["codes"]) for (s, q), r in zip(batch, rows, strict=True)]


def identify(room, text):
    rows = questions(room, text)
    refs = home._reference_spans(room.devices, text)
    parts = []
    start = 0
    for lo, hi, _ in refs:
        parts.append(text[start:lo])
        start = hi
    parts.append(text[start:])
    family = sha(_key(" 物件 ".join(parts)).encode())
    batch = [(row["state"], row["question"]) for row in rows]
    return Frame(
        sha(encoded(batch)),
        sha(encoded([room.name, [(d.name, d.kind, d.channels) for d in room.devices]])),
        family,
        tuple(d.name for _, _, d in refs),
        tuple(d.kind for _, _, d in refs),
        tuple(tuple(r["codes"]) for r in rows[1:-1]),
    )


def capture(room, text, head, score):
    """Require one forward over exactly the bound pre-existing prompt rows."""
    frame = identify(room, text)
    rows = questions(room, text)
    sizes = tuple(len(row["codes"]) for row in rows)
    saved = []

    def observe(module, args):
        if module is not head or saved:
            raise ValueError("unexpected_frame_forward")
        saved.append(features._capture(head, args, sizes))

    hook = head.register_forward_pre_hook(observe)
    try:
        # The historical paired scorer adds local location context to the
        # first and last states only after the generic row validator runs.
        paired = frame.kinds == ("lamp", "lamp")
        base = audit.final_state_questions(room, text) if paired else rows

        def run(batch):
            actual = pair._context(batch, room, text) if paired else batch
            if sha(encoded(actual)) != frame.binding:
                raise ValueError("wrong_frame_batch")
            result = score(actual)
            if sha(encoded(actual)) != frame.binding:
                raise ValueError("changed_frame_batch")
            return result

        record = score_batch(base, run, turn_review=True)
    finally:
        hook.remove()
    if len(saved) != 1 or frame != identify(room, text) or rows != questions(room, text):
        raise ValueError("incomplete_frame_capture")
    return frame, record, saved[0]
