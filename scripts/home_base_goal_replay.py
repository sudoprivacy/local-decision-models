"""Bind each offline final-state trial to the exact questions that the 9B received.

The existing local reviewers still own the complete decision. Their internal
receipt uses the original option codes and is only one part of the audit.
There is no equipment endpoint, device permission or training label here.
"""

from copy import deepcopy
from dataclasses import dataclass

import home_base_quantity_preview as preview
import home_base_release_audit as audit
from home_base_prepare import encoded, sha
from home_base_score import score_batch

from ldm import home_base as home

VERSION = "home.offline.lamp-goal-replay.v1"


@dataclass(frozen=True, repr=False)
class Review:
    binding: str
    scored_questions: str
    changed: bool
    receipt: dict


def _batches(record, final_state):
    if type(final_state) is not bool:
        raise ValueError("invalid_lamp_goal_arm")
    room = preview._input(record)
    text = record["text"]
    args = preview.amounts(room, text)
    original = preview._questions(room, text, args)[0] if args else preview.turn.questions(room, text)
    names = home._references(room, text)
    if not final_state or len(names) != 2 or any(d.kind != "lamp" for d in names):
        return original, original
    # A spoken value changes the *available choices*, never the user's wording.
    paired = audit.final_state_questions(room, args.text if args else text)
    if args:
        paired[0] = deepcopy(original[0])
        for item in paired:
            item["state"]["用户原话"] = text
    if paired[0] != original[0] or paired[-1] != original[-1] or len(original) != 4:
        raise ValueError("changed_lamp_context")
    for a, b in zip(original, paired, strict=True):
        if (
            a["state"] != b["state"]
            or a["codes"] != b["codes"]
            or a["question"]["question"] != b["question"]["question"]
            or any(
                (x != y) != (code in ("on", "off", "preserve"))
                for code, x, y in zip(
                    a["codes"], a["question"]["options"], b["question"]["options"], strict=True
                )
            )
        ):
            raise ValueError("changed_lamp_questions")
    return original, paired


def questions(record, *, final_state):
    """Unlabeled 9B input. Apply one rule across the whole unselected suite."""
    return _batches(record, final_state)[1]


def _verified(batch, trace):
    if (
        type(trace) is not dict
        or type(trace.get("votes")) is not list
        or len(trace["votes"]) != len(batch)
        or any(type(v) is not list or len(v) != 2 or type(v[1]) is not list for v in trace["votes"])
    ):
        raise ValueError("invalid_lamp_goal_trace")
    values = [row[1] for row in trace["votes"]]
    replay = score_batch(batch, lambda _: (values, trace.get("ms")), turn_review=True)
    if encoded(replay) != encoded(trace):
        raise ValueError("wrong_lamp_goal_trace")
    return replay


def evaluate(record, trace, *, final_state, options, edits, purpose, effects):
    """Replay one scored turn with frozen local reviewers and keep both bindings."""
    source = deepcopy(record)
    original, batch = _batches(source, final_state)
    scored = _verified(batch, deepcopy(trace))
    calls = 0

    def score(pairs):
        nonlocal calls
        calls += 1
        if calls != 1 or pairs != [(item["state"], item["question"]) for item in original]:
            raise ValueError("unexpected_lamp_goal_review")
        return deepcopy([v for _, v in scored["votes"]]), scored["ms"]

    parent = preview.build(score, options, edits, purpose)(source)
    if calls != 1 or encoded(record) != encoded(source) or encoded(scored) != encoded(trace):
        raise ValueError("altered_lamp_goal_turn")
    effect = effects(source, parent)
    result = effect.receipt
    if encoded(record) != encoded(source):
        raise ValueError("altered_lamp_goal_turn")
    audit._validate_shape(result)
    audit.quantities.checked(source, result)
    plan = result["plan"]
    if plan["mode"] != "advice" or plan["executed"] is not False or plan["inference_ms"] != scored["ms"]:
        raise ValueError("invalid_lamp_goal_review")
    binding = sha(encoded([VERSION, final_state, source, scored, effect.binding, result]))
    return Review(binding, scored["h"], original != batch, result)
