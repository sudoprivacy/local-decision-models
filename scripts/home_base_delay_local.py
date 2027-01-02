"""Compare single-delay proposals from the original text and registered aliases.

This module has no scheduler, client, or execution surface. The scope readout
can only discard a proposal. Device votes always come from the original 9B.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import home_base_delay_frequency as freq
import home_base_delay_learn as learn
import home_base_delay_roles as roles
import home_base_delay_scope as scope
import home_base_features as features
import home_base_readout_pack as pack
import home_base_room_service as rooms
from home_base_prepare import encoded, sha
from home_base_score import score_batch

from ldm import home_base as home
from ldm.home_base_scope import target_conflict
from ldm.home_base_yeelight import from_snapshot
from ldm.mentor.privacy import Plan, Step

VERSION = "home.delay.local.compare.v1"
CHECKED = "home.delay.local.screened.v1"


@dataclass(frozen=True)
class Screens:
    """Two additional vetoes. Both use the same frozen adapter as the first readout."""

    review: Path
    review_digest: str
    frequency: Path
    frequency_digest: str
    frequency_training: str
    update: str

    def load(self, parent, catalog, training):
        review_key = learn.contract(parent, training, "review", False)
        review = pack.restore(self.review, self.review_digest, review_key)
        config = dict(
            parent=parent, update=self.update, catalog=catalog, arm="intent", training=self.frequency_training
        )
        frequency = pack.restore(self.frequency, self.frequency_digest, freq.contract(**config))
        pin = sha(encoded([CHECKED, review_key, self.review_digest, config, self.frequency_digest]))

        def read(review_row, original_rows):
            (a,) = review.margins(review_row, contract=review_key)
            (b,) = freq.margins(frequency, original_rows, **config)
            return (a > 0, b > 0)

        return pin, read


@dataclass(frozen=True, repr=False)
class Spelling:
    room: home.Room
    text: str
    names: tuple[str, ...]


def _room(record):
    return from_snapshot(
        record["room"], record["snapshot"], registered_scenes=tuple(record.get("registered_scenes", []))
    )


def spellings(source, registry, text):
    """Canonicalize only resolved occurrences and verify them in both views."""
    home._text(text, 300)
    record, reverse = rooms._view(source, text, registry)
    actual = _room(record)
    canonical = _room(source)
    original = scope.view(actual, text)
    pieces = []
    cursor = 0
    for start, end, device in home._reference_spans(actual.devices, text):
        pieces.extend((text[cursor:start], reverse.get(device.name, device.name)))
        cursor = end
    sentence = "".join([*pieces, text[cursor:]])
    projected = scope.view(canonical, sentence)
    names = tuple(reverse.get(name, name) for name in original.names)
    if names != projected.names or projected.text != original.text:
        raise ValueError("changed_delay_mentions")
    return Spelling(actual, text, names), Spelling(canonical, sentence, names)


def _bundle(groups, score, *, full_turn=False):
    # Nest the existing validator around each group before the single call.
    # This checks input mutation and the complete output of every subgroup.
    results = [None] * len(groups)

    def visit(i, prefix):
        def forward(rows):
            joined = [*prefix, *rows]
            if i + 1 < len(groups):
                earlier, ms = visit(i + 1, joined)
            else:
                earlier, ms = score(joined)
                if len(earlier) != len(joined):
                    raise ValueError("wrong_joint_batch_size")
            prior.append((earlier[: len(prefix)], ms))
            return earlier[len(prefix) :], ms

        prior = []
        results[i] = score_batch(groups[i], forward, turn_review=full_turn and i == 1)
        return prior[0]

    visit(0, [])
    return results


def _collect(original, canonical, face, head, score, read=None, *, split_projection=False):
    questions = scope.questions(original.room, original.text)
    chosen = [questions[i] for i in learn.FACES[face]]

    def member_rows(view):
        return roles._layout(view.room, view.text)[0][1:-1]

    full = read is not None
    # In the screened version the frequency readout needs the original
    # whole-turn questions exactly as they appeared during training.
    raw_batch = roles._layout(original.room, original.text)[0] if full else member_rows(original)
    groups = [chosen + [questions[2]] if full else chosen, raw_batch]
    if original.text != canonical.text:
        groups.append(member_rows(canonical))
    # The registered room engine can fit four rows per forward. Only the
    # two scope questions need hidden states. Score a second spelling of
    # two targets separately and still require agreement on every target.
    projection = None
    if split_projection:
        if face != "dual" or full:
            raise ValueError("invalid_delay_projection")
        if len(groups) == 3 and len(groups[-1]) == 2:
            projection = groups.pop()
    sizes = tuple(len(q["codes"]) for group in groups for q in group)
    capture = []

    def observe(module, args):
        if module is not head or capture:
            raise ValueError("repeated_delay_batch")
        capture.append(features._capture(head, args, sizes))

    handle = head.register_forward_pre_hook(observe)
    try:
        results = _bundle(groups, score, full_turn=full)
    finally:
        handle.remove()
    if len(capture) != 1:
        raise ValueError("missing_delay_batch")
    ms = results[0]["ms"]
    if projection is not None:
        results.append(score_batch(projection, score))
        ms += results[-1]["ms"]
    raw = tuple(a for a, _ in results[1]["votes"])
    extras = ()
    if full:
        raw = raw[1:-1]
        first = len(groups[0])
        last = first + len(raw_batch) - 1
        extras = read(capture[0][first - 1 : first], capture[0][[first, last]].unsqueeze(0))
    projected = tuple(a for a, _ in results[2]["votes"]) if len(groups) == 3 else raw
    vector = capture[0][: len(chosen)].reshape(1, -1)
    return vector, raw, projected, [r["h"] for r in results], ms, extras


def _plan(original, canonical, registered_rooms, actions):
    if len(actions) != len(original.names):
        raise ValueError("wrong_delay_vote_count")
    changed = [i for i, code in enumerate(actions) if code != "preserve"]
    if len(changed) != 1 or actions[changed[0]] not in ("on", "off"):
        return None
    index = changed[0]
    op = actions[index]
    value = roles.seconds(original.room, original.text)
    if value is None or value != roles.seconds(canonical.room, canonical.text):
        return None
    for view in (original, canonical):
        names = scope.view(view.room, view.text).names
        request = home.Decision(
            "write", ((names[index], op),), tuple(n for i, n in enumerate(names) if i != index)
        )
        if target_conflict(view.room, view.text, request, registered_rooms):
            return None
    return Plan(
        (Step(canonical.names[index], "delay_" + op, value),),
        frozenset(n for i, n in enumerate(canonical.names) if i != index),
    )


def build(
    path,
    catalog_pin,
    *,
    weights,
    digest,
    parent,
    training,
    face,
    contrast,
    head,
    score,
    screens=None,
    split_projection=False,
):
    """Load one pinned readout and bind each comparison to both spellings."""
    contract = learn.contract(parent, training, face, contrast)
    model = pack.restore(weights, digest, contract)
    if screens is not None and (type(screens) is not Screens or face != "dual"):
        raise ValueError("invalid_delay_screens")
    extra_pin, read = screens.load(parent, catalog_pin, training) if screens else (None, None)
    source = rooms.catalog(path, catalog_pin)
    registry = rooms._registered_names(source)
    registered = tuple(source["registered_rooms"])

    def compare(text):
        rooms._current(path, catalog_pin)
        original, canonical = spellings(source, registry, text)
        vector, raw, projected, checks, ms, extras = _collect(
            original, canonical, face, head, score, read, split_projection=split_projection
        )
        (margin,) = model.margins(vector, contract=contract)
        eligible = margin > 0 and all(extras)

        def advise(votes):
            return _plan(original, canonical, registered, votes) if eligible else None

        a, b = advise(raw), advise(projected)
        plans = {"original": a, "canonical": b, "agree": a if a == b else None}

        def wire(plan):
            if plan is None:
                return dict(route="decline", steps=[], preserve=[])
            (step,) = plan.steps
            return dict(
                route="delay",
                steps=[dict(device=step.target, operation=step.action, seconds=step.value)],
                preserve=sorted(plan.preserve),
            )

        proposals = {name: wire(plan) for name, plan in plans.items()}
        schema = CHECKED if screens else VERSION
        evidence = [schema, contract, digest, catalog_pin, text, checks, proposals]
        diagnostics = {}
        if screens:
            diagnostics = {"checks": {"scope": margin > 0, "review": extras[0], "frequency": extras[1]}}
            evidence.extend([extra_pin, diagnostics])
        binding = sha(encoded(evidence))
        rooms._current(path, catalog_pin)
        return dict(
            schema=schema,
            request_binding=binding,
            proposals=proposals,
            mode="advice",
            inference_ms=ms,
            eligible=eligible,
            executed=False,
            scheduled=False,
            cloud=False,
            **diagnostics,
        )

    return compare
