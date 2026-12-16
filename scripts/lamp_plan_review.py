"""Separate the original request from a proposed lamp plan in one causal readout."""

import json
from math import isfinite

from joint_lamp_decision import model_request
from lamp_reference_partitions import ballot, labeled, score_views

VERDICTS = ("准确完整，可以立即按此方案执行", "不符合，方向或成员不对、另有要求或不应立即执行")


def proposal(names, targets, action):
    if action not in ("turn_on", "turn_off"):
        raise ValueError("Only review a uniform lamp power goal")
    if (len(names) != len(set(names)) or len(targets) != len(set(targets))
            or not 2 <= len(targets) <= len(names) or not set(targets) <= set(names)):
        raise ValueError("Unknown or ambiguous group")
    return "".join(("+" if action == "turn_on" else "-") if name in targets else "." for name in names)


def append_check(row, names, targets, action):
    # Do not expose the proposal to the scope or member decisions. Those positions
    # precede the final question in the same causal transformer.
    proposal(names, targets, action)
    plan = {"立即打开" if action == "turn_on" else "立即关闭": [n for n in names if n in targets],
            "保持": [n for n in names if n not in targets]}
    question = "现在核对另给的执行方案。" + json.dumps(plan, ensure_ascii=False)
    row["questions"].append({"kind": "choice", "question": question + "。动作和完整范围都符合原话吗？",
                             "options": list(VERDICTS)})
    return row


def supervised(text, names, scope, want, targets, action):
    row = append_check(labeled(text, names, scope, want), names, targets, action)
    row["questions"][-1]["gold"] = int(scope != 0 or want != proposal(names, targets, action))
    return row


def review_views(text, names, targets, action):
    return [model_request(append_check(ballot(text, order), order, targets, action))
            for order in (names, names[::-1])]


def assess(text, names, targets, action, responses):
    expected = proposal(names, targets, action)
    votes, parts = [], []
    for response in responses:
        values = json.loads(response) if isinstance(response, str) else response
        if not isinstance(values, list) or not values:
            raise ValueError("Missing review")
        probs = values[-1]["probs"]
        if (len(probs) != 2 or any(type(p) not in (float, int) or not isfinite(p) or not 0 <= p <= 1
                                   for p in probs) or abs(sum(probs) - 1) > 1e-4):
            raise ValueError("Invalid review")
        votes.append(probs[0] > probs[1])
        parts.append(values[:-1])
    estimate = score_views(text, names, parts)
    match = estimate["stable"] == expected
    return {"stable": estimate["stable"], "match": match, "agree": all(votes), "consistent": match and all(votes)}
