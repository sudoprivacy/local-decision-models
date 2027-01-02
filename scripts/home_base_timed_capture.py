"""Replay a bound room score and, only if requested, verify the original timing batch."""

from copy import deepcopy

from home_base_duration import timing_vote
from home_base_prepare import encoded, sha


def replay(factory, source, record, *, room, text, batch, binding, answer, score):
    """The first row group has already run. A second forward cannot propose a write."""
    if record["text"] != text or sha(encoded(batch)) != binding:
        raise ValueError("wrong_recorded_room_batch")
    frozen = encoded([source, record, batch, answer])
    seen = []

    def ask(rows):
        if not seen:
            if rows != batch or sha(encoded(rows)) != binding:
                raise ValueError("wrong_primary_batch")
            seen.append(binding)
            return deepcopy(answer)
        if len(seen) != 1:
            raise ValueError("unexpected_additional_batch")
        replies = []

        def checked(expected):
            raw = encoded(expected)
            if replies or expected != rows or raw != encoded(rows):
                raise ValueError("different_timing_batch")
            result = score(expected)
            if encoded(expected) != raw:
                raise ValueError("mutated_timing_batch")
            replies.append(deepcopy(result))
            seen.append(sha(raw))
            return result

        timing_vote(room, text, checked)
        if len(replies) != 1:
            raise ValueError("missing_timing_batch")
        return replies[0]

    plan, count, scopes = factory(ask)(source, record)
    if (
        type(count) is not int
        or type(scopes) is not int
        or count not in (1, 2)
        or count != len(seen)
        or scopes != 0
        or encoded([source, record, batch, answer]) != frozen
        or plan["executed"] is not False
        or (count == 2 and (plan["route"] not in ("mentor", "stop") or plan["steps"] or plan["preserve"]))
    ):
        raise ValueError("unverified_replay")
    return plan, tuple(seen)
