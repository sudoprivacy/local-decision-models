"""One room-level choice for two explicitly named lights. Offline only.

Classify the requested end state independently of which devices are already
on. Current observations, permission checks and dispatch are separate.
"""

import hashlib
import json
import math
from dataclasses import dataclass

_LABELS = ("+-", "-+", "++", "--", "stop")
_ALTERNATE = ("--", "stop", "-+", "+-", "++")
_QUESTION = (
    "看完整句，哪一项恰好满足这次请求的全部内容？只接受立即、并列地明确开关这两盏灯。"
    "若是转述、说明、条件、定时、先后步骤、保留不动、还涉及别的操作或不明确，就选不执行。"
)


def _targets(text, catalog):
    if type(text) is not str or not text.strip() or len(text) > 300 or "<|" in text or not text.isprintable():
        raise ValueError("invalid_utterance")
    if (
        not isinstance(catalog, (tuple, list))
        or not 2 <= len(catalog) <= 32
        or not all(type(n) is str and n.strip() == n and n and n.isprintable() for n in catalog)
        or len(set(catalog)) != len(catalog)
        or any(n in other for n in catalog for other in catalog if other != n)
    ):
        raise ValueError("ambiguous_catalog")
    pair = tuple(n for n in catalog if n in text)
    if len(pair) != 2:
        raise ValueError("expected_two_lamps")
    for name in pair:
        if name[-1].isdecimal() and any(t[:1].isdecimal() for t in text.split(name)[1:]):
            raise ValueError("partial_device_number")
    return pair


def questions(text, catalog):
    """Generate both label-blind rows before looking at any annotated plan.

    Codes always refer to catalog order. The alternate view swaps the names
    and moves every answer to a different slot, including abstention.
    """
    a, b = _targets(text, catalog)
    rows = []
    for mirror, choices in ((False, _LABELS), (True, _ALTERNATE)):
        names = [b, a] if mirror else [a, b]
        labels = []
        for code in choices:
            if code == "stop":
                labels.append("不执行这组开关操作")
                continue
            state = {a: code[0], b: code[1]}
            labels.append("，".join(("打开" if state[n] == "+" else "关闭") + n for n in names))
        observation = {"用户原话": text, "两盏灯": names}
        question = {"kind": "choice", "question": _QUESTION, "options": labels}
        rows.append((observation, question, choices))
    return rows


def training_rows(text, catalog, reviewed):
    """Require an explicit refusal label. Missing or partial labels are invalid."""
    rows = questions(text, catalog)
    pair = rows[0][0]["两盏灯"]
    if reviewed == "stop":
        answer = "stop"
    elif (
        type(reviewed) is dict
        and set(reviewed) == set(pair)
        and all(type(v) is bool for v in reviewed.values())
    ):
        answer = "".join("+" if reviewed[n] else "-" for n in pair)
    else:
        raise ValueError("incomplete_supervision")
    return [
        {
            "state": json.dumps(state, ensure_ascii=False),
            "questions": [question | {"gold": keys.index(answer)}],
        }
        for state, question, keys in rows
    ]


def proposal(text, catalog, votes):
    """Decode only matching, complete votes. No side effects or permission decisions."""
    names = _targets(text, catalog)
    if (
        type(votes) not in (tuple, list)
        or len(votes) != 2
        or votes[0] != votes[1]
        or votes[0] not in _LABELS[:-1]
    ):
        return None
    return {n: op == "+" for n, op in zip(names, votes[0], strict=True)}


@dataclass(frozen=True, repr=False)
class Ballot:
    digest: str
    votes: tuple[str | None, ...]
    elapsed_ms: int


def _digest(rows):
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def score(text, catalog, score_rows):
    """Score the two views in one batch. Neither receiver sees a proposed plan."""
    return score_views(catalog, questions(text, catalog), score_rows)


def score_views(catalog, rows, score_rows):
    """Bind two independently ordered questions and reject ties or modified inputs."""
    if len(rows) != 2:
        raise ValueError("expected_two_views")
    return score_batch(catalog, rows, score_rows)


def score_batch(catalog, rows, score_rows):
    """Bind every row of a fixed task, including any independent direction question."""
    digest = _digest([catalog, rows])
    probabilities, elapsed = score_rows([(s, q) for s, q, _ in rows])
    if (
        type(elapsed) not in (float, int)
        or not math.isfinite(elapsed)
        or elapsed < 0
        or _digest([catalog, rows]) != digest
    ):
        raise ValueError("invalid_score_response")
    votes = []
    for (_, _, codes), values in zip(rows, probabilities, strict=True):
        if len(values) != len(codes) or any(
            type(v) not in (float, int) or not math.isfinite(v) or not 0 <= v <= 1 for v in values
        ):
            raise ValueError("invalid_scores")
        winners = [k for k, v in zip(codes, values, strict=True) if v == max(values)]
        votes.append(winners[0] if len(winners) == 1 else None)
    return Ballot(digest, tuple(votes), round(elapsed))


def compare(text, catalog, ballot, independent):
    """Offline comparison only. Require the full plan, including unchanged power goals.

    The independent callback receives the same raw text, never the ballot. It
    is responsible for validating its transport, request and source. No office
    binding, authentication or device command can be conveyed here.
    """
    if (
        type(ballot) is not Ballot
        or ballot.digest != _digest([catalog, questions(text, catalog)])
        or type(ballot.elapsed_ms) is not int
        or ballot.elapsed_ms < 0
    ):
        raise ValueError("unmatched_ballot")
    plan = proposal(text, catalog, ballot.votes)
    if plan is None:
        return None
    opinion = independent(text)
    expected = {
        "source": "independent_pair",
        "goals": {n: {"op": "on" if goal else "off", "value": None} for n, goal in plan.items()},
    }
    return plan if opinion == expected else None
