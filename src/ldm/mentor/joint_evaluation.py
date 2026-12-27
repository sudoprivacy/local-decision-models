"""Evaluate offline paired votes without emitting any per-request results."""

import hashlib
import math
from dataclasses import dataclass

from . import joint_power as joint

PAIR_CLARIFICATION = """
请根据两个条件判断“形式”。整句的目的必须是要求现在操作，且不需要等待、排定先后、改变其他设备或设置规则。只有都满足时才选“立即调整”。不同灯具的开关状态彼此独立。即使一盏打开、一盏关闭，也能同时调整。并列短句可以省略连接词和礼貌用语。说出两项的次序不等于规定执行次序。
表达希望某灯亮着或灭着是在指定目标状态，明确要求保持原样或不要动才算保持。陈述现状、转述、学习、假设和问答都不能据此推断成操作。"""


def parallel_review(text, *, complete, roles, score):
    """Offline B arm. Change only the raw utterance reviewer, never process globals."""
    from . import pair_review

    def change_question(system, prompt, schema, limit):
        if system == pair_review.PROMPT:
            system += PAIR_CLARIFICATION
        return complete(system, prompt, schema, limit)

    return pair_review.evaluate(text, complete=change_question, roles=roles, score=score)


@dataclass(frozen=True, repr=False)
class Example:
    text: str
    expected: str | dict[str, bool]


@dataclass(frozen=True)
class Counts:
    requests: int
    actionable: int
    correct_plans: int
    abstained_on_action: int
    wrong_power: int
    should_stop: int
    unwanted_plans: int
    disagreed: int
    review_calls: int
    reviewed_correct: int
    reviewed_wrong: int
    reviewed_unwanted: int
    review_errors: int


def archived(text, catalog, batch, result):
    """Recover two choices from a sequential run after verifying the original frozen rows.

    Old runners did not echo a unique digest for each result. Call only on the
    original ordered file and verify the complete file externally before use.
    This is not an online protocol.
    """
    rows = joint.questions(text, catalog)
    if batch != [dict(state=s, question=q, codes=list(c)) for s, q, c in rows]:
        raise ValueError("different_questions")
    if (
        type(result) is not dict
        or set(result) != {"votes", "ms"}
        or type(result["ms"]) not in (float, int)
        or not math.isfinite(result["ms"])
        or result["ms"] < 0
        or type(result["votes"]) is not list
        or len(result["votes"]) != 2
    ):
        raise ValueError("malformed_result")
    picks = []
    for (state, _, labels), (names, pick) in zip(rows, result["votes"], strict=True):
        if names != state["两盏灯"] or (pick is not None and pick not in labels):
            raise ValueError("unmatched_vote")
        picks.append(pick)
    return joint.Ballot(joint._digest([catalog, rows]), (picks[0], picks[1]), round(result["ms"]))


def summarize(catalog, examples, ballots, *, reviews=None):
    """Compare both variants on identical examples, retaining all negative cases.

    Reviews come from a separate label-blind pass over the entire set. The
    review_calls counter measures proposals eligible for the second stage,
    not the amount of work performed during that independent pass.
    """
    if not examples or len({ex.text for ex in examples}) != len(examples):
        raise ValueError("empty_or_duplicate_examples")
    if reviews is not None and len(reviews) != len(examples):
        raise ValueError("incomplete_review")
    positive = right = miss = wrong = unwanted = disagree = 0
    calls = accepted = mistaken = unexpected = failed = 0
    for i, (example, ballot) in enumerate(zip(examples, ballots, strict=True)):
        text = example.text
        joint.training_rows(text, catalog, example.expected)
        if ballot.digest != joint._digest([catalog, joint.questions(text, catalog)]):
            raise ValueError("different_input")
        desired = None if example.expected == "stop" else example.expected
        plan = joint.proposal(text, catalog, ballot.votes)
        positive += desired is not None
        right += plan is not None and plan == desired
        miss += desired is not None and plan is None
        wrong += desired is not None and plan is not None and plan != desired
        unwanted += desired is None and plan is not None
        disagree += plan is None and tuple(ballot.votes) != ("stop", "stop")
        if reviews is None:
            continue
        record = reviews[i]
        if (
            type(record.get("seq")) is not int
            or record["seq"] != i
            or record.get("digest") != hashlib.sha256(text.encode()).hexdigest()
        ):
            raise ValueError("different_review_input")
        calls += plan is not None
        if "failure" in record:
            failed += 1
            continue
        if (
            set(record) != {"seq", "digest", "ms", "evidence"}
            or type(record["ms"]) is not int
            or record["ms"] < 0
        ):
            raise ValueError("malformed_review")
        reviewed = joint.compare(text, catalog, ballot, lambda _: record["evidence"])
        if reviewed is not None:
            accepted += reviewed == desired
            mistaken += desired is not None and reviewed != desired
            unexpected += desired is None
    return Counts(
        len(examples),
        positive,
        right,
        miss,
        wrong,
        len(examples) - positive,
        unwanted,
        disagree,
        calls,
        accepted,
        mistaken,
        unexpected,
        failed,
    )
