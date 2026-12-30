"""Three-question replication of a single contact alias experiment.

Return diagnostic decisions, never a request-kit receipt. The trusted factory
supplies the frozen reviewers, with no connection to a real gateway.
"""

from copy import deepcopy
from dataclasses import dataclass

import home_base_contact_alias as alias
import home_base_quantity_audit as audit
from home_base_prepare import encoded, sha
from home_base_score import score_batch

from ldm.home_base import Decision


@dataclass(frozen=True)
class Diagnostic:
    record: str
    scores: str
    raw: Decision
    reviewed: Decision
    explicit_preserve: tuple[str, ...]
    withdrawn: tuple[str, ...]


def questions(room, text):
    """Keep the original whole-request questions and only score the alternate device view."""
    route, _, other, scope = alias.questions(room, text)
    return [route, other, scope]


def replay(record, trace, build):
    """Validate a scored batch and project its unchanged action codes through local reviews."""
    obj = deepcopy(record)
    key = sha(encoded(obj))
    room = audit.preview._input(obj)
    text = obj["text"]
    original = alias.turn.questions(room, text)
    batch = questions(room, text)
    if type(trace) is not dict or type(trace.get("votes")) is not list or len(trace["votes"]) != 3:
        raise ValueError("expected_three_contact_scores")
    scores = [v for _, v in trace["votes"]]
    result = score_batch(batch, lambda _: (scores, trace["ms"]), turn_review=True)
    if result != trace:
        raise ValueError("unbound_alias_batch")
    raw = alias.turn.resolve(room, text, [code for code, _ in result["votes"]])
    calls = 0

    def reuse(rows):
        nonlocal calls
        calls += 1
        if calls != 1 or rows != [(q["state"], q["question"]) for q in original]:
            raise ValueError("unexpected_contact_batch")
        return deepcopy(scores), result["ms"]

    internal = build(reuse)(obj)
    if calls != 1 or sha(encoded(obj)) != key or sha(encoded(record)) != key:
        raise ValueError("inconsistent_contact_replay")
    reviewed = audit.checked(obj, internal)
    if reviewed.route == "write" and reviewed != raw:
        raise ValueError("unexpected_contact_override")
    return Diagnostic(
        key,
        sha(encoded(result)),
        raw,
        reviewed,
        tuple(internal["explicit_preserve"]),
        tuple(internal["withdrawn"]),
    )
