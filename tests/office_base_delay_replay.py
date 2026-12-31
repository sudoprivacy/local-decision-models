"""Project pinned one-shot 9B results into bounded *synthetic* queue trials only."""

from __future__ import annotations

import home_base_delay_audit as audit
import home_base_delay_trace as trace
import home_base_room_service as rooms
from home_base_prepare import encoded, sha
from office_room_delay_evidence import Trial, _check_expectation, _require


def reviewed(labels, records, *, reference, candidate, catalog, source, indices):
    """Use only the second reviewer and never repair a withheld action from its label.

    Indices identify one catalog in a potentially mixed-view benchmark. Freeze
    them before reading proposals. A wrong candidate on *any* view stops the batch.
    """
    _require(type(indices) is tuple and 1 <= len(indices) <= 16)
    _require(all(type(i) is int and i >= 0 for i in indices) and len(set(indices)) == len(indices))
    summary = audit.audit(*labels, *records, reference=reference, candidate=candidate)
    _require(not any(summary["candidate"][x] for x in ("unexpected_write", "wrong_plan")))
    truth, pairs = audit._read(*labels), audit._read(*records)
    _require(max(indices) < len(pairs))
    room = rooms.catalog(catalog, source.catalog_pin)
    jobs = []
    withheld = 0
    for i in indices:
        text, goal = truth[i]["text"], truth[i]["expected"]
        raw, reply = pairs[i][2], pairs[i][5]
        groups, _, canon = trace._questions(room, text)
        source.verify(groups, text, raw)
        _require(sum(map(len, groups)) == pairs[i][3])
        # Both name views must resolve to the same complete goal. Hybrid
        # or single-view answers count as missed, never as recovered plans.
        proposal = reply["proposals"]["agree"]
        step = audit._plan(proposal)
        if step is None:
            withheld += int(goal is not None)
            continue
        _require(proposal == goal and reply["review"] == "once")
        target, op, seconds, *held = step
        _require(set(canon.names) == {target, *held})
        _require(seconds == trace.local.roles.seconds(canon.room, canon.text))
        power = op == "delay_on"
        _check_expectation(dict(target=target, power=power, wait=seconds, preserve=held))
        origin = sha(encoded([labels[1], records[1], i, reply["request_binding"]]))
        jobs.append((Trial(origin[:32], target, power, seconds, tuple(held)), origin, "apply"))
    _require(jobs and sum(plan.seconds for plan, *_ in jobs) <= 90)
    return jobs, withheld
