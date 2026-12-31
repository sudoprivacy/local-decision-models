"""Compare single-delay proposals from the original text and registered aliases.

This module has no scheduler, client, or execution surface. The scope readout
can only discard a proposal. Device votes always come from the original 9B.
"""

from __future__ import annotations

from dataclasses import dataclass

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


def _bundle(groups, score):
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
        results[i] = score_batch(groups[i], forward)
        return prior[0]

    visit(0, [])
    return results


def _collect(original, canonical, face, head, score):
    questions = scope.questions(original.room, original.text)
    chosen = [questions[i] for i in learn.FACES[face]]

    def member_rows(view):
        return roles._layout(view.room, view.text)[0][1:-1]

    groups = [chosen, member_rows(original)]
    if original.text != canonical.text:
        groups.append(member_rows(canonical))
    sizes = tuple(len(q["codes"]) for group in groups for q in group)
    capture = []

    def observe(module, args):
        if module is not head or capture:
            raise ValueError("repeated_delay_batch")
        capture.append(features._capture(head, args, sizes)[: len(chosen)].reshape(1, -1))

    handle = head.register_forward_pre_hook(observe)
    try:
        results = _bundle(groups, score)
    finally:
        handle.remove()
    if len(capture) != 1:
        raise ValueError("missing_delay_batch")
    raw, projected = (tuple(a for a, _ in r["votes"]) for r in (results[1], results[-1]))
    return capture[0], raw, projected, [r["h"] for r in results], results[0]["ms"]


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


def build(path, catalog_pin, *, weights, digest, parent, training, face, contrast, head, score):
    """Load one pinned readout and bind each comparison to both spellings."""
    contract = learn.contract(parent, training, face, contrast)
    model = pack.restore(weights, digest, contract)
    source = rooms.catalog(path, catalog_pin)
    registry = rooms._registered_names(source)
    registered = tuple(source["registered_rooms"])

    def compare(text):
        rooms._current(path, catalog_pin)
        original, canonical = spellings(source, registry, text)
        vector, raw, projected, checks, ms = _collect(original, canonical, face, head, score)
        (margin,) = model.margins(vector, contract=contract)

        def advise(votes):
            return _plan(original, canonical, registered, votes) if margin > 0 else None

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
        binding = sha(encoded([VERSION, contract, digest, catalog_pin, text, checks, proposals]))
        rooms._current(path, catalog_pin)
        return dict(
            schema=VERSION,
            request_binding=binding,
            proposals=proposals,
            mode="advice",
            inference_ms=ms,
            eligible=margin > 0,
            executed=False,
            scheduled=False,
            cloud=False,
        )

    return compare
