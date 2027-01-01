"""Compare whole-room advice with a contextual reading of the registered room.

Offline only. No changes to the original bundle or the hardware protocol.
The planner scores the original utterance once. Only the omission detector
gets a view in which the current room's name has been marked.
"""

from __future__ import annotations

from contextvars import ContextVar
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unicodedata import normalize

import home_base_address_review as address
import home_base_lamp_family as families
import home_base_reviewed_room as reviewed
import home_base_room_kit as kit
import home_base_turn as turn
from home_base_lamp_session import _DURATION
from home_base_prepare import encoded, sha
from home_base_room_service import session_key
from home_base_values import proposal_covered

from ldm import home_base as home
from ldm.home_base_scope import target_conflict

VERSION = "home.offline.whole-room-address.v1"


def _address(room, text, site):
    """One complete current-room mention. Leave all other scope decisions alone."""
    name = room.name
    start = text.find(name)
    if (
        len(name) < 2
        or start < 0
        or text.find(name, start + 1) >= 0
        or not site
        or name not in site
        or target_conflict(room, text, home.Decision("inventory"), site)
        or _DURATION.search(normalize("NFKC", text))
        or sum(d.kind == "lamp" for d in room.devices) < 3
    ):
        return None
    # An alias, exception or individual endpoint needs a different scope review.
    aliases = tuple(home.Device(g.alias, "lamp") for g in families._candidates(room, shared_endings=True))
    if home._reference_spans(room.devices + aliases, text):
        return None
    marked = address.rooms.encode(room, text)
    end = start + len(name)
    positions = [
        a for (a, _), s in zip(marked.offsets, marked.symbols, strict=True) if s == address.rooms.MARKER
    ]
    if positions != list(range(start, end)):
        return None
    return address.spans.encode(room, text), marked, (start, end)


def _check(room, text, result):
    """Any immediate proposal must be exactly the unanimous room power vote."""
    plan = result.receipt["plan"]
    if plan["mode"] != "advice" or plan["executed"] is not False:
        raise ValueError("offline_advice_required")
    if plan["route"] != "write":
        return
    votes = tuple(v for v, _ in result.trace["votes"])
    if votes not in (("all_on", "room_now"), ("all_off", "room_now")):
        raise ValueError("unexpected_room_votes")
    raw = turn.resolve(room, text, votes)
    if (
        raw.route != "write"
        or plan["steps"] != [dict(device=n, operation=op) for n, op in raw.steps]
        or plan["preserve"]
        or "abstained" in plan
        or result.timing is not None
        or not proposal_covered(room, text, plan)
    ):
        raise ValueError("different_room_proposal")


class _BoundDetector:
    """Use the full original reviewer chain with a turn-local second opinion."""

    def __init__(self):
        self.current = ContextVar("room_omission_reader", default=None)

    def predict(self, rows):
        reader = self.current.get()
        if reader is None:
            raise ValueError("missing_room_turn")
        return reader.predict(rows)


def experiment(directory, parent, prepared):
    """Bind the original package, including its independently trained room tagger."""
    manifest = reviewed._read_manifest(directory, parent)
    update, contextual = reviewed.named._restore(
        directory / "recipe.json", manifest["recipe"], directory / "address.safetensors"
    )
    reviewed._read(directory / "update.safetensors", update)
    pin = session_key(parent, sha(Path(__file__).read_bytes()), registered_names=True)
    _, _, _, opts, *_ = prepared
    original = opts["models"]["heads"]["omission"]
    if (
        any(type(m) is not address.spans.Tagger or m.training for m in (original, contextual))
        or address.rooms.MARKER in original.lookup
        or address.rooms.MARKER not in contextual.lookup
    ):
        raise ValueError("expected_room_models")

    # Keep cancellation, place and purpose checks identical. Select a pipeline
    # before scoring, never compare two answers and choose the more permissive.
    detector = _BoundDetector()
    heads = dict(opts["models"]["heads"], omission=detector)
    contextual_opts = dict(opts, models=dict(opts["models"], heads=heads))
    variant = (*prepared[:3], contextual_opts, *prepared[4:])
    _, normal = reviewed._individual(directory, manifest, contextual, prepared)
    _, marked = reviewed._individual(directory, manifest, contextual, variant)

    def factory(score):
        regular, located = normal(score), marked(score)

        def evaluate(record):
            doc = deepcopy(record)
            room = kit.amounts._input(doc)
            text = doc["text"]
            data = _address(room, text, tuple(doc["registered_rooms"]))
            if data is None:
                return regular(record)
            reader = address._Review(original, contextual, *data)
            token = detector.current.set(reader)
            try:
                result = located(doc)
            finally:
                detector.current.reset(token)
            if doc != record:
                raise ValueError("changed_room_record")
            _check(room, text, result)
            return replace(result, binding=sha(encoded([VERSION, pin, data[2], result.binding])))

        return evaluate

    return pin, factory


def prepare(model, root, directory, parent):
    """Use a fresh experiment identity and the parent's unmodified group path."""
    manifest = reviewed._read_manifest(directory, parent)
    update, _ = reviewed.named._restore(
        directory / "recipe.json", manifest["recipe"], directory / "address.safetensors"
    )
    prepared = reviewed.named.update._prepare(model, root, update, directory / "update.safetensors")
    pin, single = experiment(directory, parent, prepared)
    key, training, _, opts, edits, purpose, guard = prepared

    def group(call):
        return kit._reviewer(key, call, opts, edits, purpose, guard)

    def build(score):
        return reviewed.named.update.groups.build(group, score, room_options=True, individual_factory=single)

    return pin, training, build
