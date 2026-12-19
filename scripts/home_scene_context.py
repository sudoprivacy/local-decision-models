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
        full = sorted(data.files) == ["center", "speech_center", "speech_weights", "weights"]
        if not full and sorted(data.files) != ["center", "weights"]:
            raise ValueError("Unexpected scene context contents")
        center, weights = data["center"], data["weights"]
        speech = (data["speech_center"], data["speech_weights"]) if full else ()
    if speech and (speech[0].shape != center.shape or speech[1].shape != (3, 5 * 4096)):
        raise ValueError("Invalid speech projection shape")
    if center.shape != (3, 5, 4096) or weights.shape != (3, 5 * 4096, 5):
        raise ValueError("Expected a three-layer 9B scene model")
    for a in (center, weights, *speech):
        if a.dtype != np.float32 or not np.isfinite(a).all() or not np.any(a):
            raise ValueError("Invalid scene parameters")
        a.flags.writeable = False
    return (center, weights, *speech)


def readout(features, model):
    center, weights = model[:2]
    if (center.ndim != 3 or center.shape[:2] not in ((3, 3), (3, 5)) or np.shape(features) != center.shape
            or weights.shape != (3, center.shape[-1] * center.shape[1], 5)):
        raise ValueError("Expected complete scene readout")
    x = np.asarray(features, dtype=np.float32) - center
    scale = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(scale).all() or np.any(scale <= 1e-9):
        raise ValueError("Degenerate scene features")
    view = (x / scale).reshape(3, -1)
    return vote((view[:, None, :] @ weights)[:, 0])


def discussion_veto(features, model):
    """Only veto when the three projections agree on discussion or trial."""
    if not isinstance(model, tuple) or len(model) == 2:
        return False
    _, _, center, weights = model
    if (np.shape(features) != center.shape or center.ndim != 3 or center.shape[:2] != (3, 5)
            or weights.shape != (3, 5 * center.shape[2])):
        raise ValueError("Incomplete scene speech model")
    x = np.asarray(features, dtype=np.float32) - center
    scale = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(scale).all() or np.any(scale <= 1e-9):
        raise ValueError("Degenerate scene speech features")
    scores = ((x / scale).reshape(3, -1) * weights).sum(axis=1)
    if not np.isfinite(scores).all():
        raise ValueError("Invalid discussion scores")
    return bool((scores > 0).all())


def rescue_eligible(text, scenes, route, votes, ballots):
    """Only reconsider an unresolved, unique name. Never replace a device delegation."""
    return (len(scenes) == 1 and route == "clarify_scene" and len(votes) == 3
            and votes[0] is True and votes[1] is None and votes[2] in ("scene", "unclear")
            and text.count(scenes[0]["name"]) == 1 and text != scenes[0]["name"] and ballots == 3)


def referent_questions(text, title):
    """Distinguish naming a whole scene from describing a device within it."""
    from home_room_request_purpose import purpose_question, scene_command_review

    _, purpose, labels = purpose_question(text)
    state = {"用户原话": text, "已登记的场景名称": title}
    subject = (state, "用户现在要求实际操作的对象是什么？",
               {"saved": "原话点名的已登记整套场景「" + title + "」", "devices": "直接要求操作的设备或设备组",
                "other": "要求不完整、含有例外、说的是别的版本、不是立即执行或没有明确目标"})
    checks = scene_command_review(text, title)
    if not checks:
        raise ValueError("A single full scene mention is required")
    return [*checks, subject], [
        (state, purpose, labels),
        (state, "当前用户是否直接要求现在启动已登记的整套场景？",
         {"start": "现在按原样运行", "other": "其他，包括提问、引用、否定、预约、取消、条件和额外要求"}),
        (state, "用户要求的是现在按登记方案操作，还是试验、讨论或另作安排？",
         {"other": "试用、预演、转述、说明、延后、取消、不同版本或者不确定", "start": "本人现在要求按登记的原方案实际启动"}),
        subject,
    ]


def contextual_route(scorer, text, scenes, choose, choose_intent, *, resolve_name=None):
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

    def pick(state, question, options):
        result, elapsed = choose(state, question, options)
        # Only reconsider the unresolved *name* ballot before the generic
        # device/unclear fallback. Never rewrite a completed device decision.
        model = scorer.scene_context
        if (result is None and resolve_name is not None and len(answers) == 1 and answers[0] is True
                and set(options) == {scenes[0]["id"], None} and len(observations) == 1
                and isinstance(model, tuple) and len(model) == 4
                and readout(observations[0], model) == 3 and not discussion_veto(observations[0], model)):
            accepted, extra = resolve_name()
            elapsed += extra
            if accepted:
                result = scenes[0]["id"]
        answers.append(result)
        return result, elapsed

    action, scene_id, elapsed = scene_route(text, scenes, pick, choose_intent=intent)
    if len(observations) != 1:
        raise ValueError("Missing original scene intent features")
    ballots = readout(observations[0], scorer.scene_context)
    candidate = rescue_eligible(text, scenes, action, answers, ballots)
    if (candidate or (action == "run_scene" and ballots > 0)) and discussion_veto(observations[0], scorer.scene_context):
        # Do not reconsider an unresolved title if the speaker is checking status.
        if candidate:
            return action, scene_id, elapsed, ballots, False
        # The plugin still needs the nominated scene for its existing read,
        # text and schedule paths. The zero-ballot path already does this check.
        purpose = scorer.request_purpose(text)
        elapsed += purpose["inference_ms"]
        if purpose["purpose"] not in ("text", "help", "read", "rule"):
            return "clarify_scene", None, elapsed, ballots, False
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
