"""Opt-in frequency-aware synthetic room worker for local delay previews.

The client receives the unchanged room advice format. The only new decision
is to decline a one-off preview on an existing handoff. No timing, feature
vector or score can authorize a device command.
"""

from __future__ import annotations

import argparse
import math
import os
import re
from pathlib import Path

import home_base_delay_frequency as freq
import home_base_duration as duration
import home_base_room_service as room
from home_base_prepare import encoded, sha

from ldm import home_base as home

VERSION = "home.room.frequency-preview.v1"
REASON = "single_delay_unconfirmed"


def release_pin(*, parent, update, catalog, training, weights):
    """The old preview and the guarded preview must never share a socket."""
    key = freq.contract(parent, update, catalog, "intent", training)
    if type(weights) is not str or not re.fullmatch("[0-9a-f]{64}", weights):
        raise ValueError("invalid_frequency_weights")
    return sha(encoded([VERSION, key, weights]))


def _accepts_batch(rows):
    if len(rows) not in (3, 4):
        return False
    named = rows[-1][0].get("点名对象")
    return (
        isinstance(named, dict)
        and len(named) == len(rows) - 2
        and set(named.values()) == {home.KINDS["lamp"]}
    )


def bind(build, score, head, read, pin):
    """Scope the activation to one request in the single-user serial worker."""

    def propose(source, record):
        text = record["text"]
        first = True
        sample = []

        def scored(rows):
            nonlocal first
            if not first:
                return score(rows)
            first = False
            if not duration._DURATION.search(text) or not _accepts_batch(rows):
                return score(rows)
            with freq.capture(head, rows, text) as copied:
                result = score(rows)
            sample.extend(copied)
            return result

        plan, batches, scopes = build(scored)(source, record)
        room._advice(plan)
        if not sample or plan["route"] != "mentor":
            return plan, batches, scopes
        # A single negative or tied vote can only decline. Leave direct plans,
        # existing stops and the original whole-turn result untouched.
        margin = read(sample[0].unsqueeze(0))
        if type(margin) is not float or not math.isfinite(margin):
            raise ValueError("invalid_frequency_result")
        if margin > 0:
            return plan, batches, scopes
        binding = sha(encoded([VERSION, pin, plan["request_binding"], REASON]))
        declined = dict(plan, route="stop", abstained=REASON, request_binding=binding)
        room._advice(declined)
        return declined, batches, scopes

    return propose


def _planner(args, pin):
    import home_base_readout_pack as pack
    import home_base_room_update as updates
    from swift.model.decision_head import get_scoring_head, maybe_load_trained_scoring_head

    parent, training, select, opts, edits, purpose, guard = updates._prepare(
        args.model, args.bundle, args.update_sha256, args.review_update
    )
    if parent != args.parent_sha256:
        raise ValueError("wrong_frequency_parent")
    ctx = dict(
        parent=parent,
        update=args.update_sha256,
        catalog=args.catalog_sha256,
        training=args.training_sha256,
        arm="intent",
    )
    classifier = pack.restore(args.weights, args.weights_sha256, freq.contract(**ctx))
    replay = updates.contact.base.replay
    adapter = args.bundle / "request" / "planner" / "core" / "adapter"
    replay.checked_adapter(adapter, training)
    engine = replay.load_engine(args.model, adapter)
    if not maybe_load_trained_scoring_head(engine.model, str(adapter)):
        raise ValueError("missing_scoring_head")
    head = get_scoring_head(engine.model)
    if head is None:
        raise ValueError("missing_scoring_head")
    engine.max_batch_size = 4
    engine.template.truncation_strategy = "raise"
    replay.checked_adapter(adapter, training)

    def score(rows):
        responses, elapsed = replay.score_option_rows(engine, rows)
        return [replay.option_probabilities(x) for x in responses], round(elapsed)

    def factory(call):
        return updates.kit._reviewer(parent, call, opts, edits, purpose, guard)

    individual = updates._factory(args.update_sha256, select, opts, edits, purpose, guard)

    def build(call):
        return updates.groups.build(factory, call, room_options=True, individual_factory=individual)

    def read(x):
        (margin,) = freq.margins(classifier, x, **ctx)
        return margin

    return bind(build, score, head, read, pin)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("mode", choices=("pin", "serve"))
    for name in ("parent", "update", "weights", "catalog", "training"):
        parser.add_argument("--" + name + "-sha256", required=True)
    for name in ("model", "bundle", "review-update", "weights", "directory", "catalog"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--digest")
    parser.add_argument("--seconds", type=int, default=600)
    parser.add_argument("--requests", type=int, default=100)
    args = parser.parse_args()
    pin = release_pin(
        parent=args.parent_sha256,
        update=args.update_sha256,
        weights=args.weights_sha256,
        catalog=args.catalog_sha256,
        training=args.training_sha256,
    )
    if args.mode == "pin":
        print(pin)
        return
    if args.digest != pin or any(
        p is None
        for p in (args.model, args.bundle, args.review_update, args.weights, args.directory, args.catalog)
    ):
        parser.error("missing runtime or mismatched release")
    if not 1 <= args.seconds <= 86400 or not 1 <= args.requests <= 10000:
        parser.error("bounded session required")
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    import home_base_preview_worker as worker
    import torch

    torch.set_num_threads(1)
    room.wire.check_owner(args.directory, directory=True)
    room._registered_names(room.catalog(args.catalog, args.catalog_sha256))
    key = room.session_key(pin, args.catalog_sha256, registered_names=True, lamp_sets=True, room_options=True)
    planner = _planner(args, pin)
    handler = room.handler(
        key, args.catalog, args.catalog_sha256, planner, registered_names=True, lamp_sets=True
    )
    worker.listen(args.directory, key, handler, seconds=args.seconds, requests=args.requests)


if __name__ == "__main__":
    main()
