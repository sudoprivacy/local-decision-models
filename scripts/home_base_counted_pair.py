"""Versioned two-lamp proposal input for the offline 9B kit, with no device API."""

from __future__ import annotations

import home_base_scope_prompt_replay as experiment
import home_base_turn as turn
from home_base_prepare import encoded, sha
from home_base_target_spans import EXTRA, Tagger, encode, labels

from ldm import home_base as home

VERSION = "home.counted.pair.v1"


def _spans(model, row):
    if type(model) is not Tagger or model.training:
        raise ValueError("expected_frozen_detector")
    (spans,) = model.predict([row])
    if type(spans) is not tuple:
        raise ValueError("invalid_detected_ranges")
    labels(row, [(start, end, EXTRA) for start, end in spans])
    return frozenset(spans)


def matched_extra(room, text, first, second):
    """Only agreement on an identical span may add a supplementary veto."""
    if first is second:
        raise ValueError("repeated_detector")
    row = encode(room, text)
    return bool(_spans(first, row) & _spans(second, row))


def questions(room, text, *, arm="counts"):
    if arm not in ("counts", "level_counts"):
        raise ValueError("invalid_counted_arm")
    refs = home._references(room, text)
    if len(refs) != 2 or any(d.kind != "lamp" for d in refs):
        raise ValueError("expected_two_lamps")
    return experiment.questions(room, text, arm)


def binding(room, text):
    # Keep the full candidate question set distinct from every prior schema.
    return sha(encoded([VERSION, turn.binding(room, text), questions(room, text)]))


def score_turn(room, text, score, *, arm="counts"):
    batch = questions(room, text, arm=arm)
    trace = experiment.probe(room, text, arm, score)
    base = experiment.checked_decision(room, text, arm, trace)
    route, review = trace["route"], trace["review"]
    return batch, base, dict(ms=route["ms"], votes=route["votes"] + review["votes"])


class LevelCounts:
    """Opt-in preview protocol. Even unchanged prompts cannot reuse older receipts."""

    VERSION = "home.counted.pair.levels.v1"
    matched_extra = staticmethod(matched_extra)

    @classmethod
    def binding(cls, room, text):
        batch = questions(room, text, arm="level_counts")
        return sha(encoded([cls.VERSION, turn.binding(room, text), batch]))

    @staticmethod
    def score_turn(room, text, score):
        return score_turn(room, text, score, arm="level_counts")


def archived(room, text, trace, *, arm="counts"):
    """Recheck both raw sections before allowing a replay of this one private request."""
    batch = questions(room, text, arm=arm)
    experiment.checked_decision(room, text, arm, trace)
    raw = encoded(trace)
    expected = [(row["state"], row["question"]) for row in batch]

    def score(queries):
        if queries != expected or raw != encoded(trace):
            raise ValueError("changed_counted_request")
        return [v[1] for part in ("route", "review") for v in trace[part]["votes"]], trace["route"]["ms"]

    return score
