"""Offline positional check for two opposite power events on one lamp.

Infer which events survive separately from the first direction. Reuse the
raw sequence observation. A disagreement can only veto, never repair a plan.
"""

from dataclasses import dataclass

import home_base_lamp_sequence as seq
import torch
from home_base_prepare import encoded, sha

VERSION = "home.offline.lamp-events.v1"
ROLES = ("direct", "first", "last", "both", "withdraw", "other")
POWER = ("on", "off")


@dataclass(frozen=True)
class Reading:
    role: str
    first: str | None

    def __post_init__(self):
        if self.role not in ROLES or (
            self.first is not None if self.role == "other" else self.first not in POWER
        ):
            raise ValueError("invalid_event_reading")

    def supports(self, draft):
        """A direct or reduced step must agree with the exact proposed direction."""
        if type(draft) is not seq.Draft or draft.kind != "single":
            return False
        if self.role not in ("direct", "first", "last"):
            return False
        index = POWER.index(self.first)
        return draft.states == (POWER[1 - index if self.role == "last" else index],)


def training_pin(room, examples, kit):
    seq.speech.contract(kit)
    if not 1 <= len(examples) <= seq.linear.MAX_TRAIN:
        raise ValueError("invalid_event_training_size")
    rows = []
    seen = set()
    for text, reading in examples:
        pair = seq._names(room, text)
        if type(reading) is not Reading or text in seen:
            raise ValueError("invalid_event_example")
        seen.add(text)
        rows.append((sha(encoded(text)), pair, reading.role, reading.first))
    return sha(encoded([VERSION, seq.layers.VERSION, kit, rows]))


@dataclass(frozen=True, repr=False)
class Study:
    kit: str
    training: str
    models: tuple

    def predict(self, room, texts, features, *, kit, observed):
        if kit != self.kit or list(observed) != [sha(encoded(t)) for t in texts]:
            raise ValueError("wrong_event_observations")
        for text in texts:
            seq._names(room, text)
        views = [x for x, _ in seq.layers._columns(features, kit)]
        if len(views[0]) != len(texts):
            raise ValueError("misaligned_event_features")
        roles, direct, initial = (seq._score(block, views) for block in self.models)
        answers = []
        for role, one, first in zip(roles, direct, initial, strict=True):
            direction = one if role == 0 else first
            if role is None or ROLES[role] == "other" or direction is None:
                answers.append(Reading("other", None))
            else:
                answers.append(Reading(ROLES[role], POWER[direction]))
        return answers


def fit(room, examples, features, *, kit, training, observed, held):
    """Train direct and two-event directions on disjoint examples."""
    if torch.get_num_threads() != 1:
        raise ValueError("single_cpu_thread_required")
    if training_pin(room, examples, kit) != training:
        raise ValueError("wrong_event_training")
    texts = [t for t, _ in examples]
    seq.light.check_split(texts, held, [d.name for d in room.devices if d.kind == "lamp"])
    views = [x for x, _ in seq.layers._columns(features, kit)]
    if list(observed) != [sha(encoded(t)) for t in texts] or len(views[0]) != len(texts):
        raise ValueError("wrong_event_observations")
    labels = [r for _, r in examples]
    tasks = (
        (len(ROLES), [ROLES.index(r.role) for r in labels]),
        (2, [POWER.index(r.first) if r.role == "direct" else None for r in labels]),
        (2, [POWER.index(r.first) if r.role not in ("direct", "other") else None for r in labels]),
    )
    models = []
    for count, classes in tasks:
        take = [i for i, y in enumerate(classes) if y is not None]
        values = [classes[i] for i in take]
        models.append(tuple(seq._fit(x[take], values, count) for x in views))
    return Study(kit, training, tuple(models))


def veto(answer, reading):
    """Retain raw disagreements. Never replace a rejected step with its opposite."""
    if type(answer) is not seq.Comparison or type(reading) is not Reading:
        raise ValueError("invalid_event_comparison")
    if answer.agreed != (answer.joint if answer.joint == answer.factored else None):
        raise ValueError("inconsistent_event_comparison")
    if not answer.agreed or answer.agreed.kind != "single" or reading.supports(answer.agreed):
        return answer
    stopped = seq.Draft("uncertain")
    return seq.Comparison(stopped, stopped, stopped)
