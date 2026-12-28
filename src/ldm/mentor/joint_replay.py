"""Offline two-view replay of the fixed synthetic room. Never a control receipt.

Keep the complete goal separate from the observed lamp state. A replay is
evidence for a question, not a new device reading or an authenticated vote.
"""

from . import joint_power, joint_preserve
from .nine_wire import LAMPS, MODEL

SCHEMA = "mentor.synthetic.preserve.replay.v1"


def measure(text, score_rows):
    """Only pass the two original, label-free views to the local scoring head."""
    ballot = joint_preserve.score(text, tuple(LAMPS), score_rows)
    return {
        "schema": SCHEMA,
        "model": MODEL,
        "executed": False,
        "synthetic_preview": True,
        "digest": ballot.digest,
        "votes": list(ballot.votes),
        "inference_ms": ballot.elapsed_ms,
    }


def recover(text, record):
    """Recreate both questions to reject stale, swapped or malformed samples."""
    if (
        type(record) is not dict
        or set(record)
        != {"schema", "model", "executed", "synthetic_preview", "digest", "votes", "inference_ms"}
        or record["schema"] != SCHEMA
        or record["model"] != MODEL
        or record["executed"] is not False
        or record["synthetic_preview"] is not True
        or type(record["votes"]) is not list
        or len(record["votes"]) != 2
    ):
        raise ValueError("invalid_replay")
    questions = joint_preserve.questions(text, tuple(LAMPS))
    for vote, (_, _, choices) in zip(record["votes"], questions, strict=True):
        if vote is not None and (type(vote) is not str or vote not in choices):
            raise ValueError("invalid_vote")
    ballot = joint_power.Ballot(record["digest"], tuple(record["votes"]), record["inference_ms"])
    return joint_preserve.proposal(text, tuple(LAMPS), ballot)


def unresolved(baseline):
    """Do not turn another refusal, missing evidence or an accepted plan into a retry."""
    return (
        type(baseline) is dict
        and baseline.get("结果") == "unconfirmed_roles"
        and baseline.get("实物写入") is False
        and baseline.get("云端调用") is False
        and baseline.get("路径") == "本地 9B → 本地 30B 对照"
        and "冲突" not in baseline
        and "计划" in baseline
        and baseline["计划"] is None
        and type(baseline.get("9B")) is dict
        and baseline["9B"].get("动作") == "clarify"
        and baseline["9B"].get("待确认目标") in LAMPS
        and baseline["9B"].get("候选") is None
    )


def trial(text, record, *, score, review, complete, baseline):
    """Shadow the original decision. Return goals for comparison, never executable steps.

    A diagnostic may reconcile an unresolved pair, never replace a decided
    room action. The existing observer validates the frame, devices and
    purpose response. Its old per-lamp answers remain intact in the trace.
    """
    from . import nine_wire, preview_checks, preview_context

    if not unresolved(baseline):
        return None
    goals = recover(text, record)
    if goals is None:
        return None
    target = next(n for n in goals if goals[n] != "preserve")
    if baseline["9B"]["待确认目标"] != target:
        return None
    power = goals[target] == "on"
    purposes = []

    def observe(schema, observation, original):
        if original != text:
            raise ValueError("changed_utterance")
        answer = score(schema, observation, original)
        if (
            answer.get("mode") != "advice"
            or answer.get("model") != MODEL
            or answer.get("executed") is not False
        ):
            raise ValueError("invalid_advice")
        if schema == "request.purpose":
            purposes.append((answer.get("purpose"), answer.get("operation")))
        return answer

    root = nine_wire.run(text, score=observe)
    result = root["result"]
    if (
        root["entry"] != "delegate"
        or result["action"] != "clarify"
        or result.get("target") != LAMPS[target]
        or len(purposes) != 1
        or purposes[0]
        not in (("operate", "named_power"), ("operate", "primary_on" if power else "primary_off"))
    ):
        return None

    # An independent reading of the unchanged raw turn and its local alias
    # projection must agree on *both* roles before the extra vetoes run.
    evidence = review(text)
    ballot = joint_power.Ballot(record["digest"], tuple(record["votes"]), record["inference_ms"])
    if joint_preserve.compare_context(text, tuple(LAMPS), ballot, lambda _: evidence, complete) != goals:
        return None
    if preview_checks.check(text, evidence["alias"], True, complete=complete) != "verified":
        return None
    if not preview_context._immediate(text, tuple(goals), complete):
        return None
    return goals
