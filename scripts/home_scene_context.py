"""Optional review of an unambiguous scene mention using the original intent pass."""

from hashlib import sha256
from io import BytesIO

import numpy as np
from scene_grounding_probe import capture, vote


def load_context(path, digest):
    if not path or not digest or path.stat().st_size > 2_000_000:
        raise ValueError("Expected a pinned scene context file")
    blob = path.read_bytes()
    if sha256(blob).hexdigest() != digest:
        raise ValueError("Unexpected scene context digest")
    with np.load(BytesIO(blob), allow_pickle=False) as data:
        if sorted(data.files) != ["center", "weights"]:
            raise ValueError("Unexpected scene context contents")
        center, weights = data["center"], data["weights"]
    if center.shape != (3, 5, 4096) or weights.shape != (3, 5 * 4096, 5):
        raise ValueError("Expected a three-layer 9B scene model")
    for a in (center, weights):
        if a.dtype != np.float32 or not np.isfinite(a).all() or not np.any(a):
            raise ValueError("Invalid scene parameters")
        a.flags.writeable = False
    return center, weights


def readout(features, model):
    """Return the original immediate-action count for offline comparisons."""
    return assess(features, model)[0]


def assess(features, model):
    """Keep unanimous partial-scene evidence from the same intent pass."""
    center, weights = model
    if (center.ndim != 3 or center.shape[:2] not in ((3, 3), (3, 5)) or np.shape(features) != center.shape
            or weights.shape != (3, center.shape[-1] * center.shape[1], 5)):
        raise ValueError("Expected complete scene readout")
    x = np.asarray(features, dtype=np.float32) - center
    scale = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(scale).all() or np.any(scale <= 1e-9):
        raise ValueError("Degenerate scene features")
    view = (x / scale).reshape(3, -1)
    scores = (view[:, None, :] @ weights)[:, 0]
    ballots = vote(scores)
    # The four competing classes are now, version, partial and other. The
    # independent binary output must also reject immediate full execution.
    partial = (scores[:, 2] > scores[:, [0, 1, 3]].max(axis=1)) & (scores[:, 4] < 0)
    return ballots, bool(partial.all())


def rescue_eligible(text, scenes, route, votes, ballots):
    """Only reconsider an unresolved, unique name. Never replace a device delegation."""
    return (len(scenes) == 1 and route == "clarify_scene" and len(votes) == 3
            and votes[0] is True and votes[1] is None and votes[2] in ("scene", "unclear")
            and text.count(scenes[0]["name"]) == 1 and text != scenes[0]["name"] and ballots == 3)


def contextual_route(scorer, text, scenes, choose, choose_intent):
    """Return a proposal only. The employee plugin still verifies purpose, scope and each action."""
    from home_registered_scene import scene_route

    observations, answers = [], []

    def intent(state, question, options):
        scorer.ensure_loaded()
        if state != {"用户原话": text, "可用场景名称": [scenes[0]["name"]]}:
            raise ValueError("Unexpected intent state")
        with capture(scorer.engine.model, scorer.utterance_tokenizer, state, observations, title_context=True):
            result, elapsed = choose_intent(state, question, options)
        answers.append(result)
        return result, elapsed

    def pick(*args):
        result, elapsed = choose(*args)
        answers.append(result)
        return result, elapsed

    action, scene_id, elapsed = scene_route(text, scenes, pick, choose_intent=intent)
    if len(observations) != 1:
        raise ValueError("Missing original scene intent features")
    ballots, partial = assess(observations[0], scorer.scene_context)
    # A fixed scene cannot carry a partial plan. This is only a clarification:
    # do not invent a smaller device operation or ask a scheduler to save it.
    if partial and action == "delegate":
        return "clarify_scene", None, elapsed, ballots, False
    candidate = rescue_eligible(text, scenes, action, answers, ballots)
    return action, scene_id, elapsed, ballots, candidate


def reconsider(scorer, text, scene, action, scene_id, ballots, candidate):
    """Keep every passive route. Only a strict, immediate command can gain a new scene."""
    elapsed = 0
    if candidate:
        accepted, elapsed = scorer.review_scene_command(text, scene["name"], strict=True)
        if not accepted:
            return action, scene_id, elapsed
    if candidate or (action == "run_scene" and ballots == 0):
        purpose = scorer.request_purpose(text)
        elapsed += purpose["inference_ms"]
        if candidate:
            if purpose["purpose"] == "operate":
                return "run_scene", scene["id"], elapsed
            return action, scene_id, elapsed
        if purpose["purpose"] not in ("text", "help", "read", "rule"):
            return "clarify_scene", None, elapsed
    return action, scene_id, elapsed
