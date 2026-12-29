"""Single-batch offline comparison of pinned whole-turn and endpoint prompts.

This experiment has its own response format. Never relabel a changed review
as evidence from the original model interface or route a result to hardware.
"""

from __future__ import annotations

from copy import deepcopy

import home_base_scope_prompt_study as study
import home_base_turn as turn
from home_base_prepare import encoded, sha
from home_base_score import score_batch

from ldm import home_base as home

VERSION = "home.scope.full.prompt.study.v1"


def questions(room, text, arm):
    review = "counts" if arm in ("focus", "level_counts") else arm
    if review not in study.ARMS:
        raise ValueError("invalid_arm")
    batch = turn.questions(room, text)
    batch[-1] = study.questions(room, text)[study.ARMS.index(review)]
    if arm == "level_counts" and any(
        code.startswith("brightness:") for row in batch[1:-1] for code in row["codes"]
    ):
        batch[0]["question"]["question"] += (
            "计算需要改变的灯具数量：调某盏灯的亮度算一次改动，开关另一盏也算一次。不要把百分数当成另一台设备。"
        )
    if arm == "focus":
        refs = home._references(room, text)
        if len(refs) != 2 or any(d.kind != "lamp" for d in refs):
            raise ValueError("expected_two_lamps")
        for i, (row, ref) in enumerate(zip(batch[1:-1], refs, strict=True), 1):
            if row["state"]["指定对象"] != ref.name:
                raise ValueError("reference_order_mismatch")
            row["question"]["question"] += (
                f"指定对象是原话中第{i}个提到的灯。分别判断每盏灯自己的要求。"
                "明确要求它维持现状时选保持原样，不要套用另一盏灯的动作。"
            )
    return batch


def probe(room, text, arm, score):
    """Score real route, per-target and review questions together exactly once."""
    batch = questions(room, text, arm)
    if not 2 <= len(batch) <= 4:
        raise ValueError("invalid_question_count")
    digest = sha(encoded([VERSION, arm, turn.binding(room, text), batch]))
    queries = [(q["state"], q["question"]) for q in batch]
    saved = deepcopy(queries)
    raw, ms = score(queries)
    if saved != queries or digest != sha(encoded([VERSION, arm, turn.binding(room, text), batch])):
        raise ValueError("input_changed")
    vectors = list(raw)
    # Apply the standard probability checks to both sections of this one
    # response. The original four-question validator accepts only its own prompt.
    route = score_batch(batch[:-1], lambda _: (vectors[:-1], ms))
    review = score_batch(batch[-1:], lambda _: (vectors[-1:], ms))
    return dict(version=VERSION, arm=arm, binding=digest, route=route, review=review)


def checked_decision(room, text, arm, response):
    """Bind a receipt to its arm and reconstruct all votes before resolving."""
    if type(response) is not dict or response.get("arm") != arm or response.get("version") != VERSION:
        raise ValueError("wrong_scope_experiment")
    try:
        parts = [response["route"], response["review"]]
        raw = [v[1] for part in parts for v in part["votes"]]
        result = probe(room, text, arm, lambda _: (raw, parts[0]["ms"]))
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("invalid_scope_experiment") from exc
    if result != response or encoded(result) != encoded(response):
        raise ValueError("inconsistent_scope_experiment")
    votes = [v[0] for part in parts for v in part["votes"]]
    return turn.resolve(room, text, votes)
