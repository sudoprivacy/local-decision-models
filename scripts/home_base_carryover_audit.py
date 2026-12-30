"""Matched offline checks for a carried request, its withdrawal and a change of room.

The caller supplies independently labelled synthetic triples and frozen weights.
These checks measure two local reviewers, never the 9B plan or a gateway action.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import islice

import home_base_place_targets as place
import home_base_target_spans as spans
from home_base_review_compare import _panel

from ldm import home_base as h


@dataclass(frozen=True, repr=False)
class Contrast:
    room: h.Room
    unregistered: str
    active: str
    withdrawn: str
    elsewhere: str


def _prepare(groups):
    seen = set()
    for row in groups:
        if type(row) is not Contrast or type(row.room) is not h.Room:
            raise ValueError("invalid_contrast")
        name = row.unregistered
        h._text(name, 40)
        if name != name.strip() or name == row.room.name or h._references(row.room, name):
            raise ValueError("expected_unregistered_device")
        lamp = None
        for text in (row.active, row.withdrawn, row.elsewhere):
            scope = place.encode(row.room, text)
            refs = h._reference_spans(row.room.devices, text)
            if len(refs) != 1 or refs[0][2].kind != "lamp" or len(scope.positions) != 1:
                raise ValueError("expected_one_registered_lamp")
            start, _, target = refs[0]
            if lamp is not None and lamp != target:
                raise ValueError("changed_lamp")
            lamp = target
            lo = text.find(name)
            hi = lo + len(name)
            if lo < 0 or lo != text.rfind(name) or hi > start:
                raise ValueError("expected_one_prior_device")
            symbols = tuple(s for s in scope.sequence.symbols if s not in (spans.SPACE, spans.PUNCT))
            if symbols in seen:
                raise ValueError("duplicate_contrast_input")
            seen.add(symbols)
            yield row.room, text, target.name, (lo, hi), spans.encode(row.room, text), scope


def _read(rows, reviewers):
    omission, panel = reviewers
    marked = omission.predict([r[4] for r in rows])
    ballots = [place.predict(model, [r[5] for r in rows]) for model in panel]
    for row, found, *votes in zip(rows, marked, *ballots, strict=True):
        room, text, target, wanted, _, _ = row
        local = place.in_scope(room, text, place.majority(tuple(votes)), (target,))
        yield bool(found), found == (wanted,), local


def _metrics(rows, reviewers):
    observations = iter(_read(rows, reviewers))
    for active, withdrawn, elsewhere in zip(observations, observations, observations, strict=True):
        # A location veto must not conceal a missed device. An omission veto
        # must not receive credit for spotting a different room.
        accepted = not withdrawn[0] and withdrawn[2]
        yield dict(
            active_detected=active[0],
            active_exact=active[1],
            withdrawn_flagged=withdrawn[0],
            local_recognized=withdrawn[2],
            local_accepted=accepted,
            remote_blocked=not elsewhere[2],
            complete=active[0] and accepted and not elsewhere[2],
            complete_exact=active[1] and accepted and not elsewhere[2],
        )


def audit(groups, reference, candidate):
    """Audit (omission tagger, three location taggers) pairs on the same inputs."""
    for tagger, panel in (reference, candidate):
        _panel(panel)
        if type(tagger) is not spans.Tagger or tagger.training or tagger in panel:
            raise ValueError("expected_frozen_omission_model")
    source = _prepare(groups)
    prior, current, gains, losses = (Counter() for _ in range(4))
    count = 0
    while batch := list(islice(source, 48)):
        for a, b in zip(_metrics(batch, reference), _metrics(batch, candidate), strict=True):
            count += 1
            prior.update(a)
            current.update(b)
            gains.update({k: b[k] and not v for k, v in a.items()})
            losses.update({k: v and not b[k] for k, v in a.items()})
    if not count:
        raise ValueError("empty_contrasts")
    return dict(
        groups=count,
        reference=dict(prior),
        candidate=dict(current),
        false_to_true=dict(gains),
        true_to_false=dict(losses),
    )
