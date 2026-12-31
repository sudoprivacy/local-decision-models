"""Offline single-lamp omission review with an independently trained room-aware tagger.

The original detector can request a second opinion only about a span entirely
inside the current room name. This module never proposes a target or an action.
"""

from dataclasses import dataclass

import home_base_room_spans as rooms
import home_base_target_spans as spans

from ldm import home_base as home
from ldm.home_base_scope import target_conflict


def _alerts(model, row):
    (hits,) = model.predict([row])
    if type(hits) is not tuple or any(
        type(item) is not tuple
        or len(item) != 2
        or any(type(i) is not int for i in item)
        or not 0 <= item[0] < item[1] <= row.offsets[-1][1]
        for item in hits
    ):
        raise ValueError("invalid_review_spans")
    return hits


@dataclass(frozen=True, repr=False)
class _Review:
    original: spans.Tagger
    contextual: spans.Tagger
    plain: spans.Row
    marked: spans.Row
    address: tuple[int, int]

    def predict(self, rows):
        if len(rows) != 1 or rows[0] != self.plain:
            raise ValueError("unexpected_review_input")
        hits = _alerts(self.original, self.plain)
        start, end = self.address
        if not hits or any(not start <= a < b <= end for a, b in hits):
            return [hits]
        second = _alerts(self.contextual, self.marked)
        # Preserve the original veto if either the address or any other
        # part of the utterance is still suspect in the marked view.
        return [hits if second else ()]


def bind(original, contextual, room, text, registered_rooms):
    """Bind a new reviewer per request, leaving the shared detectors immutable."""
    if (
        any(type(m) is not spans.Tagger or m.training for m in (original, contextual))
        or rooms.MARKER in original.lookup
        or rooms.MARKER not in contextual.lookup
    ):
        raise ValueError("expected_independent_room_detector")
    if not registered_rooms or room.name not in registered_rooms:
        return original
    refs = home._reference_spans(room.devices, text)
    start = text.find(room.name)
    if (
        len(refs) != 1
        or refs[0][2].kind != "lamp"
        or len(room.name) < 2
        or start < 0
        or text.find(room.name, start + 1) >= 0
        or target_conflict(room, text, home.Decision("inventory"), registered_rooms)
    ):
        return original
    plain = spans.encode(room, text)
    marked = rooms.encode(room, text)
    end = start + len(room.name)
    positions = [a for (a, _), s in zip(marked.offsets, marked.symbols, strict=True) if s == rooms.MARKER]
    if positions != list(range(start, end)):
        return original
    return _Review(original, contextual, plain, marked, (start, end))


def options(base, contextual, room, text, registered_rooms):
    """Copy only the affected options for one unmodified input. Never edit a shared kit."""
    models = base["models"]
    heads = models["heads"]
    detector = bind(heads["omission"], contextual, room, text, registered_rooms)
    if detector is heads["omission"]:
        return base
    return dict(base, models=dict(models, heads=dict(heads, omission=detector)))
