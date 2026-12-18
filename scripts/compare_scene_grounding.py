"""Offline comparison of agreement with the unmodified scene-ranking model."""

from contextlib import contextmanager
from time import perf_counter

import numpy as np
from scene_grounding_probe import capture, vote


def compile_readout(features, labels):
    """Create projections using only training rows. No raw turns are required at inference."""
    classes = ("now", "version", "partial", "other")
    if len(features) != len(labels) or set(labels) != set(classes):
        raise ValueError("Invalid scene training labels")
    x = np.asarray(features, dtype=np.float32)
    if x.ndim != 4 or x.shape[1:3] not in ((3, 3), (3, 5)) or not np.isfinite(x).all():
        raise ValueError("Invalid scene features")
    targets = np.asarray([[float(y == k) for k in classes] + [1 if y == "now" else -1]
                          for y in labels], np.float64)
    center = x.mean(axis=0)
    normalized = _normalize(x - center)
    weights = []
    for layer in range(3):
        view = normalized[:, layer].reshape(len(x), -1)
        kernel = (view @ view.T).astype(np.float64) / x.shape[2]
        dual = np.linalg.solve(kernel + np.eye(len(x)) * 0.05, targets)
        weights.append(view.T @ dual / x.shape[2])
    return center, np.asarray(weights, np.float32)


def _normalize(x):
    scale = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(scale).all() or np.any(scale <= 1e-9):
        raise ValueError("Degenerate scene features")
    return x / scale


def readout(features, model):
    center, weights = model
    if (center.ndim != 3 or center.shape[:2] not in ((3, 3), (3, 5)) or np.shape(features) != center.shape
            or weights.shape != (3, center.shape[-1] * center.shape[1], 5)):
        raise ValueError("Expected complete scene readout")
    view = _normalize(np.asarray(features, dtype=np.float32) - center).reshape(3, -1)
    return vote((view[:, None, :] @ weights)[:, 0])


def rescue_eligible(text, scenes, route, votes, ballots):
    """Only reconsider an unresolved, unique name. Never replace a device delegation."""
    return (len(scenes) == 1 and route == "clarify_scene" and len(votes) == 3
            and votes[0] is True and votes[1] is None and votes[2] in ("scene", "unclear")
            and text.count(scenes[0]["name"]) == 1 and text != scenes[0]["name"] and ballots == 3)


@contextmanager
def audit(scorer, model, report):
    """Instrument a dedicated isolated scorer and restore its original methods on exit."""
    from home_decision_provider import TiedDecision
    from home_room_request_purpose import scene_command_review

    original = scorer.registered_scene
    score = scorer.option_votes

    def checked(text, catalog):
        scenes = catalog["scenes"]
        title_context = model[0].shape[1] == 5
        if len(scenes) != 1 or (title_context and text.count(scenes[0]["name"]) != 1):
            return original(text, catalog)
        collected = []
        votes = []
        title = scenes[0]["name"]

        def collect(specs, role):
            if role == "scene_intent":
                state = specs[0][0]
                if state != {"用户原话": text, "可用场景名称": [title]}:
                    raise ValueError("Scene context changed")
                with capture(scorer.engine.model, scorer.utterance_tokenizer, state, collected,
                             title_context=title_context):
                    outcomes, ms = score(specs, role)
            else:
                outcomes, ms = score(specs, role)

            def traced():
                for answer in outcomes:
                    votes.append(answer)
                    yield answer
            return traced(), ms

        started = perf_counter()
        scorer.option_votes = collect
        try:
            answer = original(text, catalog)
        finally:
            scorer.option_votes = score
        ballots = readout(collected[0], model) if len(collected) == 1 else None
        candidate = rescue_eligible(text, scenes, answer["action"], votes, ballots)
        record = dict(original=answer["action"], votes=ballots, eligible=candidate, rescued=False)
        report.append(record)
        if candidate:
            # The incumbent full command review remains mandatory. Only a
            # positive immediate command qualifies, not a pass-through to booking.
            checks = scene_command_review(text, title)
            if checks:
                answers, ms = score(checks, "default")
                expected = ["direct", title, "run"] + (["plain"] if len(checks) == 4 else [])
                try:
                    record["rescued"] = list(answers) == expected
                except TiedDecision:
                    pass
                answer = {**answer, "inference_ms": answer["inference_ms"] + ms}
                if record["rescued"]:
                    answer.update(action="run_scene", scene_id=scenes[0]["id"])
        record["catalog_ms"] = round((perf_counter() - started) * 1000, 2)
        return answer

    scorer.registered_scene = checked
    try:
        yield
    finally:
        scorer.registered_scene = original
        scorer.option_votes = score
