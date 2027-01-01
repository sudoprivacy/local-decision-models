"""Experimental speech and room planning workers on a single frozen local 9B.

Only use on the private evaluation socket. No dispatch, schedule creation or
training labels are supported here.
"""

import json
import math
import os
from pathlib import Path

import home_base_readout as linear
import home_base_speech_layers as layers
import home_base_speech_vote as speech
import home_base_speech_wire as protocol
import torch
from home_base_prepare import sha

MAX_BYTES = 2 * 1024 * 1024


def readouts(source, digest, kit):
    """Load the private safetensors pack only after verifying the full pinned bytes."""
    return _readouts(source, digest, kit, {"kit": kit, "version": layers.VERSION})


def _readouts(source, digest, kit, expected_metadata):
    from safetensors.torch import load

    if source.is_symlink() or not source.is_file() or not 8 < source.stat().st_size <= MAX_BYTES:
        raise ValueError("invalid_speech_file")
    with source.open("rb") as f:
        data = f.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES or sha(data) != digest:
        raise ValueError("wrong_speech_digest")
    size = int.from_bytes(data[:8], "little")
    if not 0 < size <= min(len(data) - 8, 16384):
        raise ValueError("invalid_speech_header")
    header = json.loads(data[8 : 8 + size], object_pairs_hook=protocol.wire._unique)
    if type(header) is not dict or header.get("__metadata__") != expected_metadata:
        raise ValueError("wrong_speech_metadata")
    tensors = load(data)
    models = []
    width = None
    for block in (*layers.LAYERS, "final"):
        for view in layers.VIEWS:
            prefix = f"{block}_{view}_"
            center, weight, bias = (tensors.pop(prefix + k, None) for k in ("center", "weight", "intercept"))
            if (
                any(
                    v is None or v.dtype != torch.float64 or not v.isfinite().all()
                    for v in (center, weight, bias)
                )
                or center.ndim != 1
                or not 1 <= center.numel() <= linear.MAX_WIDTH
                or width not in (None, center.numel())
                or weight.shape != center.shape
                or not weight.any()
                or bias.ndim != 0
            ):
                raise ValueError("invalid_speech_tensors")
            width = center.numel()
            models.append(linear.Readout(center, weight, float(bias), layers.contract(kit, block, view)))
    if tensors:
        raise ValueError("unexpected_speech_tensors")
    return tuple(models)


def observation(engine, head, score, text):
    """Observe one turn once. No model answer, plan or matching label is reused."""
    rows = [speech.question(text)]
    with layers.observe(engine.model, head, engine.template.tokenizer, rows) as captured:
        (votes,), _ = score(rows)
    if (
        len(votes) != 2
        or any(type(p) not in (int, float) or not 0 <= p <= 1 for p in votes)
        or not math.isclose(sum(votes), 1.0, abs_tol=1e-3)
    ):
        raise ValueError("invalid_speech_forward")
    (features,) = captured
    return features


def classify(engine, head, score, models, kit, text):
    """One real forward pass per requested opinion. Never fall back to label matching."""
    features = observation(engine, head, score, text)
    (margin,) = layers.margins(models, features, kit=kit)
    return margin > 0


def serve(
    directory: Path,
    model,
    root,
    kit,
    catalog,
    catalog_pin,
    weights,
    digest,
    *,
    seconds,
    requests,
    reviews: Path | None = None,
    review_pin: str | None = None,
    lighting_training: str | None = None,
    sequence_weights: Path | None = None,
    sequence_digest: str | None = None,
    sequence_training: str | None = None,
):
    """Share an engine, never an answer. Each review only receives the exact utterance."""
    import home_base_preview_worker as worker
    import home_base_replay as replay
    import home_base_room_kit as room
    import home_base_room_service as service
    import home_base_set_session as sets

    if (reviews is None) != (review_pin is None):
        raise ValueError("missing_review_bundle_or_digest")
    sequence = any(x is not None for x in (sequence_weights, sequence_digest, sequence_training))
    if sequence:
        if any(
            x is None
            for x in (sequence_weights, sequence_digest, sequence_training, lighting_training, reviews)
        ):
            raise ValueError("incomplete_sequence_review")
        pin = protocol.sequence_key(
            kit, catalog_pin, digest, review_pin, lighting_training, sequence_digest, sequence_training
        )
    elif lighting_training is not None:
        if reviews is None:
            raise ValueError("lighting_requires_reviewed_room")
        pin = protocol.lighting_key(kit, catalog_pin, digest, review_pin, lighting_training)
    elif reviews is not None:
        pin = protocol.reviewed_key(kit, catalog_pin, digest, review_pin)
    else:
        pin = protocol.key(kit, catalog_pin, digest)
    protocol.wire.check_owner(directory, directory=True)
    if not 1 <= seconds <= 3600 or not 1 <= requests <= 4096:
        raise ValueError("bounded_study_required")
    torch.set_num_threads(1)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    if lighting_training is not None:
        from home_base_light_intent import Intent

        lighting = Intent.load(weights, digest=digest, kit=kit, training=lighting_training)
    else:
        models = readouts(weights, digest, kit)
    if sequence:
        import home_base_sequence_review as ordered

        study = ordered.load(sequence_weights, digest=sequence_digest, kit=kit, training=sequence_training)
    options = dict(registered_names=True, lamp_sets=True)
    if reviews is None:
        _, training, opts, edits, purpose, guard = room._checked(model, root, kit)

        def build(score):
            def factory(call):
                return room._reviewer(kit, call, opts, edits, purpose, guard)

            return sets.build(factory, score)

        key = service.session_key(kit, catalog_pin, **options)
    else:
        import home_base_reviewed_room as reviewed

        # The speech weights belong to the parent. The room session belongs
        # to its reviewed descendant. Neither digest can stand in for the other.
        service._registered_names(service.catalog(catalog, catalog_pin))
        reviewed._read(root / "room.json", kit, limit=1024 * 1024)
        training, build = reviewed.prepare(model, root, reviews, review_pin)
        reviewed._read(root / "room.json", kit, limit=1024 * 1024)
        key = service.session_key(review_pin, catalog_pin, room_options=True, **options)

    from swift.model.decision_head import get_scoring_head, maybe_load_trained_scoring_head

    # The planner's runtime is part of its pinned manifest. Use its verified
    # loader and scorer unchanged, retaining the engine only in this worker.
    adapter = root / "request" / "planner" / "core" / "adapter"
    replay.checked_adapter(adapter, training)
    engine = replay.load_engine(model, adapter)
    if not maybe_load_trained_scoring_head(engine.model, str(adapter)):
        raise RuntimeError("missing_trained_scoring_head")
    engine.max_batch_size = 4
    engine.template.truncation_strategy = "raise"
    replay.checked_adapter(adapter, training)

    def score(rows):
        responses, ms = replay.score_option_rows(engine, rows)
        return [replay.option_probabilities(r) for r in responses], round(ms)

    head = get_scoring_head(engine.model)
    if head is None:
        raise ValueError("missing_speech_head")
    engine.model.eval()
    head.eval()

    def judge(text):
        if lighting_training is not None:
            return lighting.classify(engine, head, score, text)
        return classify(engine, head, score, models, kit, text)

    propose = build(score)
    if sequence:

        def compare(catalog_room, text):
            return ordered.classify(study, engine, head, score, catalog_room, text)

        propose = ordered.wrap(propose, compare, pin)
    answer = service.responder(key, catalog, catalog_pin, propose, **options)
    # This worker owns its process. Restrict the socket at bind time, even
    # when the launching shell uses a permissive mask.
    previous = os.umask(0o077)
    try:
        worker.listen(
            directory, pin, protocol.handler(answer, judge, pin), requests=requests, seconds=seconds
        )
    finally:
        os.umask(previous)
