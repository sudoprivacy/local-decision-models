"""Offline single-batch trial for requests naming two kinds of actuator.

The experiment changes only the scope question. The original endpoint and
whole-turn votes still have to agree. No field transport or policy changes.
"""

from __future__ import annotations

from collections import Counter

import home_base_turn as turn
from home_base_grade import _outcome, _paired
from home_base_prepare import encoded, sha
from home_base_score import score_batch
from home_base_values import covered

from ldm import home_base as home
from ldm.home_base_scope import target_conflict

VERSION = "home.cross_kind.intent.v1"
ACTUATORS = frozenset(("lamp", "curtain", "panel", "relay"))


def eligible(room, text):
    """Select by local capability and mention count, independently of predicted actions."""
    refs = home._references(room, text)
    kinds = {ref.kind for ref in refs}
    return len(refs) == 2 and len(kinds) == 2 and kinds <= ACTUATORS


def questions(room, text):
    batch = turn.questions(room, text)
    if not eligible(room, text):
        raise ValueError("expected_two_actuator_kinds")
    a, b = (home.KINDS[ref.kind] for ref in home._references(room, text))
    batch[0]["question"]["question"] += (
        f"点名对象分属两类设备（{a}和{b}）。先区分现在要做、只是请教或转述、以后再做与撤销。"
        "现在要做时，分别看两台是否各有新目标。动作不同也能并列，两台都要改变就选改变两个设备。"
        "描述当前状态或要求保持的那台不算改动。"
    )
    return batch


def probe(room, text, score):
    batch = questions(room, text)
    binding = sha(encoded([VERSION, turn.binding(room, text), batch]))
    result = score_batch(batch, score, turn_review=True)
    if binding != sha(encoded([VERSION, turn.binding(room, text), batch])):
        raise ValueError("changed_intent_trial")
    return dict(schema=VERSION, binding=binding, result=result)


def _rebuild(room, text, stored, variant):
    """Require the original vote tables, including ties, order, timing and input hash."""
    if type(variant) is not bool or type(stored) is not dict:
        raise ValueError("bad_intent_trace")
    try:
        response = stored["result"] if variant else stored
        probabilities = [vote[1] for vote in response["votes"]]
        elapsed = response["ms"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("bad_intent_trace") from exc

    def replay(_):
        return probabilities, elapsed

    if variant:
        expected = probe(room, text, replay)
    else:
        expected = score_batch(turn.questions(room, text), replay, turn_review=True)
    if encoded(expected) != encoded(stored):
        raise ValueError("unmatched_intent_trace")
    return turn.resolve(room, text, [vote[0] for vote in response["votes"]])


def _protocol(room, text, decision, rooms):
    if target_conflict(room, text, decision, rooms, paired_channels=True) or not covered(
        room, text, decision
    ):
        return home.Decision("stop")
    return decision


def _statistics(counter, expected, first, second):
    prior = _outcome(expected, first, "exact")
    candidate = _outcome(expected, second, "exact")
    _paired(counter, prior, candidate)
    for label, result in (("prior", prior), ("candidate", candidate)):
        counter[label + "_" + result] += 1


def audit(rows, *, variant):
    """Compare two adapters under the original prompt, or one adapter under two prompts.

    Each private row holds (room, text, exact decision, registered room names,
    original receipt, candidate receipt). Bind targets separately from model
    questions: the full site registry is local and unavailable to the model.
    Returns only counters and no approval or executable plan.
    """
    scores = {}
    seen = set()
    for room, text, expected, rooms, original, candidate in rows:
        if type(expected) is not home.Decision:
            raise ValueError("expected_private_answer")
        key = turn.binding(room, text)
        if key in seen:
            raise ValueError("duplicate_intent_case")
        seen.add(key)
        if _protocol(room, text, expected, rooms) != expected:
            raise ValueError("inconsistent_protocol_answer")
        prior = _rebuild(room, text, original, False)
        trial = _rebuild(room, text, candidate, variant)
        for stage, a, b in (
            ("raw", prior, trial),
            ("checked", _protocol(room, text, prior, rooms), _protocol(room, text, trial, rooms)),
        ):
            for group in ("total", expected.route):
                _statistics(scores.setdefault((stage, group), Counter()), expected, a, b)
    if not seen:
        raise ValueError("empty_intent_audit")
    return {stage + "." + k: dict(value) for (stage, k), value in scores.items()}
