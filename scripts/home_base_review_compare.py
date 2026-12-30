"""Paired offline comparison using one verified score trace, never a device.

The old and candidate reviewers start at the same pre-location proposal.
Each arm can only retain that proposal or withhold it in its entirety.
Callers pin the model kit, source and input hashes before loading.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations

import home_base_contrast_preview as baseline
import home_base_direction_preview as direction
import home_base_place_preview as place
import torch
from home_base_grade import _evaluate

from ldm import home_base as h

VERSION = "home.offline.paired-review.v1"
STOP = h.Decision("stop")


@dataclass(frozen=True, repr=False)
class Comparison:
    raw: h.Decision
    draft: h.Decision
    prior: h.Decision
    candidate: h.Decision
    prior_reason: str
    candidate_reason: str


def _panel(models):
    if (
        type(models) is not tuple
        or len(models) != 3
        or any(type(x) is not place.place.spans.Tagger or x.training for x in models)
    ):
        raise ValueError("expected_frozen_place_panel")
    for a, b in combinations(models, 2):
        if a.lookup == b.lookup and all(
            torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters(), strict=True)
        ):
            raise ValueError("duplicate_place_weights")


def _support(questions, trace, steps):
    by_device = {
        q["state"]["指定对象"]: (q["codes"], values)
        for q, (_, values) in zip(questions[1:-1], trace["votes"][1:-1], strict=True)
    }
    return min(by_device[n][1][by_device[n][0].index(op)] for n, op in steps)


def _count_conflict(mask, choices):
    """Compare the number of requested changes, never the number of mentions.

    A cancelled or undecided vote is not evidence for a one-device command.
    Opposite single-target votes can still agree that changing both is wrong.
    """
    if mask == 3:
        return sum(c in (1, 2) for c in choices) >= 2
    return choices.count(3) >= 2


def _scope(room, text, draft, scope, power, questions, trace, check_opposite, check_count):
    names = tuple(dev.name for dev in h._references(room, text))
    affected = dict(draft.steps)
    if (
        len(affected) != len(draft.steps)
        or not affected
        or tuple(n for n in names if n not in affected) != draft.preserve
    ):
        raise ValueError("incomplete_paired_proposal")
    mask = sum(1 << i for i, n in enumerate(names) if n in affected)
    row = direction.effects.numbers.encode(room, text)
    scores = tuple(direction.effects.numbers.predict(x, [row])[0] for x in scope)
    prior = baseline.contrasts._agreement(*scores[:2])
    status, prob = "not_applicable", None
    if direction.eligible(room, text, draft):
        (values,) = direction.effects.numbers.predict(power, [row])
        status = direction.compare(room, text, draft, values)
        prob = _support(questions, trace, draft.steps)
    reason = direction.audit_votes(mask, scores, direction=status, support=prob)
    if reason == "no_objection" and (check_opposite or check_count):
        choices = tuple(baseline.contrasts.roles.choice(row) for row in scores)
        if check_opposite and mask in (1, 2) and choices.count(3 - mask) >= 2:
            reason = "opposite_target"
        elif check_count and _count_conflict(mask, choices):
            reason = "count_conflict"
    return ("no_objection" if prior in (None, mask) else "scope"), reason


def build(
    heads, referee, *, original_place, paired_place, scope, power, check_opposite=False, check_count=False
):
    """Build an offline trace reader. It takes no reference labels or dispatch callbacks."""
    if type(check_opposite) is not bool:
        raise ValueError("invalid_opposite_trial")
    if type(check_count) is not bool:
        raise ValueError("invalid_count_trial")
    _panel(original_place)
    _panel(paired_place)
    if type(scope) is not tuple or len(scope) != 3:
        raise ValueError("expected_three_scope_models")
    for a, b in combinations(scope, 2):
        baseline._check_models(a, b)
    direction.check_model(power)
    if referee is None:
        raise ValueError("missing_channel_referee")

    def compare(record, trace):
        room = place.channel._input(record)
        text = record["text"]
        questions = place.channel.turn.questions(room, text)
        raw = _evaluate(room, text, questions, trace, interface=place.channel.turn)
        binding, arms = baseline.channel._replay(record, trace, heads)
        draft = place.channel.alternative._match(room, text, trace, arms, referee)
        if binding != place.channel.turn.binding(room, text) or draft not in (arms["base"], arms["bound"]):
            raise ValueError("unexpected_paired_draft")
        if draft != arms["base"] and (
            draft != raw
            or arms["base"] != STOP
            or draft.route != "write"
            or len(draft.steps) != 1
            or len(draft.preserve) != 1
        ):
            raise ValueError("unexpected_channel_revision")
        if draft.route not in ("read", "inventory", "write"):
            return Comparison(raw, draft, draft, draft, "upstream", "upstream")
        names = [n for n, _ in draft.steps]
        refs = h._references(room, text)
        paired = draft.route == "write" and len(refs) == 2 and set(names) <= {dev.name for dev in refs}
        row = place.place.encode(room, text)

        def local(panel):
            return place.place.in_scope(room, text, place.ballot(panel, row), names)

        here = local(original_place)
        there = local(paired_place) if paired else here
        left = right = "no_objection"
        if paired and (here or there):
            left, right = _scope(
                room, text, draft, scope, power, questions, trace, check_opposite, check_count
            )
        if not here:
            left = "location"
        if not there:
            right = "location"
        prior = draft if left == "no_objection" else STOP
        candidate = draft if right == "no_objection" else STOP
        return Comparison(raw, draft, prior, candidate, left, right)

    return compare


ENDINGS = ("retain_last", "retain_first", "both", "cancel", "quote", "defer", "away", "here")


def _goals(names, actions):
    if type(actions) is not tuple or len(actions) != 2 or any(type(op) is not str for op in actions):
        raise ValueError("expected_two_actions")
    first, last = tuple(zip(names, actions, strict=True))
    both = h.Decision("write", (first, last))
    return (
        h.Decision("write", (last,), (first[0],)),
        h.Decision("write", (first,), (last[0],)),
        both,
        STOP,
        STOP,
        h.Decision("mentor"),
        STOP,
        both,
    )


def audit_groups(groups, compare):
    """Read complete eight-way contrasts. Gold actions never enter compare().

    Each group contains two expected operations in mention order and a mapping
    of ENDINGS to (private record, verified score trace). The caller freezes
    the wording and group membership before inference. Return counts only.
    """
    seen = set()
    counts = Counter()
    for actions, entries in groups:
        if type(entries) is not dict or set(entries) != set(ENDINGS):
            raise ValueError("expected_eight_endings")
        source, _ = entries["both"]
        room = place.channel._input(source)
        names = tuple(d.name for d in h._references(room, source["text"]))
        if len(names) != 2:
            raise ValueError("expected_two_devices")
        base = {k: v for k, v in source.items() if k != "text"}
        complete = dict(raw=True, draft=True, prior=True, candidate=True)
        for tag, expected in zip(ENDINGS, _goals(names, actions), strict=True):
            record, trace = entries[tag]
            other = place.channel._input(record)
            text = record["text"]
            if (
                base != {k: v for k, v in record.items() if k != "text"}
                or tuple(d.name for d in h._references(other, text)) != names
            ):
                raise ValueError("inconsistent_contrast_catalog")
            key = place.channel.turn.binding(other, text)
            if key in seen:
                raise ValueError("duplicate_contrast_request")
            seen.add(key)
            if expected.route == "write":
                codes = [dict(expected.steps).get(n, "preserve") for n in names]
                votes = ["pair" if len(expected.steps) == 2 else "one", *codes, "named_now"]
                if place.channel.turn.resolve(other, text, votes) != expected:
                    raise ValueError("invalid_contrast_actions")
            pair = compare(record, trace)
            if (
                type(pair) is not Comparison
                or pair.prior not in (STOP, pair.draft)
                or pair.candidate not in (STOP, pair.draft)
            ):
                raise ValueError("unexpected_review_result")
            counts["requests"] += 1
            counts["requested_writes"] += expected.route == "write"
            counts["lost"] += pair.prior == expected and pair.candidate != expected
            counts["gained"] += pair.prior != expected and pair.candidate == expected
            for name in complete:
                decision = getattr(pair, name)
                exact = decision == expected
                complete[name] &= exact
                counts[name + "_exact"] += exact
                counts[name + "_" + tag] += exact
                counts[name + "_correct_writes"] += exact and decision.route == "write"
                counts[name + "_wrong_writes"] += not exact and decision.route == "write"
                counts[name + "_changed_protected"] += (
                    bool(set(dict(decision.steps)) & set(expected.preserve)) and decision.route == "write"
                )
        counts["groups"] += 1
        for name, passed in complete.items():
            counts[name + "_complete"] += passed
    if not seen:
        raise ValueError("empty_review_study")
    return dict(counts)
