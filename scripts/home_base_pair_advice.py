"""Separate offline catalog trial. A learned extent mismatch vetoes the whole pair."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import home_base_catalog_advice as advice
import home_base_pair_update as pair
from home_base_prepare import encoded, sha

from ldm import home_base as home

registered = advice.scene.registered
constraints = advice.constraints
VERSION = "home.offline.pair-catalog.v1"


def _review(room, text, frame, plan, assess, digest):
    """Require agreement on both the touched set and the explicit preserve set."""
    advice.room._advice(plan)
    if plan["route"] != "write":
        return plan
    if not pair.members.supports(frame) or pair.plans.frames.identify(room, text) != frame:
        raise ValueError("wrong_paired_frame")
    signal = assess(room, text)
    if signal not in (*constraints.EXTENTS, "uncertain"):
        raise ValueError("unknown_extent_review")
    first, second = frame.names
    keep = {"both": [], "keep_first": [first], "keep_second": [second]}.get(signal)
    touched = [step["device"] for step in plan["steps"]]
    matches = (
        keep is not None
        and keep == plan["preserve"]
        and sorted(touched + keep) == sorted(frame.names)
        and all(step["operation"] in ("on", "off") for step in plan["steps"])
    )
    bound = sha(encoded([VERSION, digest, frame.binding, plan, signal, matches]))
    checked = dict(plan, request_binding=bound)
    if not matches:
        checked.update(route="stop", steps=[], preserve=[], abstained="paired_extent_unverified")
    advice.room._advice(checked)
    return checked


def _select(original, paired, assess, digest):
    """Choose once, before inference, using only the registered device schema."""

    def propose(source, record):
        room = advice.trace.local._room(record)
        text = record["text"]
        refs = home._reference_spans(room.devices, text)
        if len(refs) != 2 or refs[0][2].name == refs[1][2].name or any(d.kind != "lamp" for _, _, d in refs):
            return original(source, record)
        frame = pair.plans.frames.identify(room, text)
        if not pair.members.supports(frame):
            return original(source, record)
        plan, batches, scopes = paired(source, record)
        return _review(room, text, frame, plan, assess, digest), batches, scopes

    return propose


def start(
    trial,
    *,
    kit,
    catalog,
    catalog_pin,
    directory,
    manifest_pin,
    weights,
    weights_pin,
    contract,
    guard,
    entry,
):
    """Use verified private checkpoints, in one synthetic preview worker only."""
    if (
        type(trial) is not advice.scene.Trial
        or trial.digest != advice.scene.review._pin(kit)
        or trial.parent.lamp_candidate is None
    ):
        raise ValueError("wrong_pair_trial")
    advice.ui.catalog_room(catalog, catalog_pin)
    if not 1 <= len(advice.room.catalog(catalog, catalog_pin).get("registered_scenes", [])) <= 19:
        raise ValueError("invalid_scene_count")
    parent = trial.parent
    reviews = advice.load(directory, manifest_pin, parent.adapter, catalog_pin)
    child = pair.load(weights, weights_pin, parent=parent.lamp_candidate, contract=contract, arm="extent")
    assess = constraints.load(guard, entry, version=constraints.PAIR)
    sources = [sha(Path(module.__file__).read_bytes()) for module in (advice, constraints, pair)]
    digest = sha(
        encoded(
            [
                VERSION,
                sha(Path(__file__).read_bytes()),
                sources,
                kit,
                catalog_pin,
                manifest_pin,
                child.digest,
                contract,
                entry,
            ]
        )
    )
    shared = []

    def capture(score, head):
        shared.append((score, head))
        return parent.factory(score, head)

    original = replace(trial, parent=replace(parent, factory=capture)).start(kit)
    ((score, head),) = shared
    propose = child.bind(base_digest=parent.candidate.keys.base, head=head, score=score)

    def unexpected(*args):
        raise ValueError("unexpected_paired_route")

    # The original registered planner retains catalog, omission and room checks.
    bound = registered._planner(propose, unexpected, parent.review, digest)
    paired = registered.prior._local_handoffs(bound, digest)
    selected = _select(original, paired, assess, digest)
    follow = reviews.bind(catalog, digest, score, head)
    return advice._preview(catalog, catalog_pin, digest, selected, reviews.assess, follow)
