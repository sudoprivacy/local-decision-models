"""Grade paired lamp rehearsals after transport, replay and restoration checks.

Keep the fixed requested targets separate from the set of required writes.
Do not infer intent, consent or correct execution from matching final states.
"""

import json
from dataclasses import dataclass

from home_base_office_power import PowerCase, frame


@dataclass(frozen=True)
class Result:
    plan_correct: bool
    wrong_proposal: bool
    review_correct: bool | None
    outcome: str
    required: int

    @property
    def complete(self):
        return self.plan_correct and self.outcome in ("withheld", "already", "changed")


def _op(value):
    if value is None:
        return "preserve"
    return "on" if value else "off"


def _matches(plan, expected):
    if not expected:
        return plan["route"] in ("stop", "mentor") and not plan["steps"] and not plan["preserve"]
    steps = [dict(device=n, operation=_op(v)) for n, v in expected.items() if v is not None]
    return (
        plan["route"] == "write"
        and plan["steps"] in (steps, steps[::-1])
        and plan["preserve"] == [n for n, v in expected.items() if v is None]
    )


def _receipt(output, targets, written):
    if len(targets) == 2:
        meta = output["metadata"]
        data = meta.get("office_batch_readback", {})
        counts = dict(
            targets=2, at_goal=2, retained_lamps=2, retained_lamps_changed=0, verified_writes=written
        )
        return (
            data.get("status") == "verified"
            and data.get("write_receipts_complete", True) is True
            and all(type(data.get(k)) is int and data[k] == v for k, v in counts.items())
        )
    if not written:
        return output["summary"] == "目标灯已处于请求的状态。"
    ((name, value),) = targets
    try:
        data = json.loads(output["summary"].rsplit("\n\n", 1)[1])
    except (IndexError, json.JSONDecodeError):
        return False
    return (
        type(data) is dict
        and data.get("lamp_name") == name
        and data.get("requested_power") is value
        and data.get("power_after") is value
        and data.get("gateway_ack") is True
        and data.get("executed") is True
    )


def _commands(trial, before):
    writes = {}
    for name, value in trial["commands"]:
        if name not in before or name in writes or type(value) is not bool:
            raise ValueError("invalid_or_duplicate_write")
        writes[name] = value
    if type(trial["packets"]) is not int or trial["packets"] != int(bool(writes)):
        raise ValueError("unexpected_packet_count")
    return writes


def grade(trial, expected):
    """Expected maps two names to power or preserve (None), or is empty for no immediate action."""
    before = frame(trial["before"])
    after = frame(trial["after"])
    if type(expected) is not dict or (
        expected
        and (
            len(expected) != 2
            or not expected.keys() <= trial["before"].keys()
            or any(v is not None and type(v) is not bool for v in expected.values())
            or len(set(expected.values()) - {None}) != 1
        )
    ):
        raise ValueError("invalid_paired_case")
    targets = tuple((n, v) for n, v in expected.items() if v is not None)
    required = {n: v for n, v in targets if trial["before"][n][0] is not v}
    writes = _commands(trial, trial["before"])
    plans = trial["plans"]
    correct = _matches(plans[0], expected)
    reviewed = trial["review"]
    if reviewed is not None:
        if expected:
            reviewed = reviewed == dict(
                source="independent_pair", goals={n: dict(op=_op(v), value=None) for n, v in expected.items()}
            )
        else:
            reviewed = reviewed.get("source") == "independent_pair" and "reason" in reviewed
    actions = [phase for phase, _ in trial["events"]]
    needed = ["planner", "sample", "reviewer"]
    if len(targets) == 2:
        needed += ["card", "sample", "planner", "sample"] if required else ["sample"]
    elif required:
        # The original single-lamp route rechecks the blinded target and
        # rescans before scoring again, without a batch confirmation.
        needed += ["sample", "planner"]
    approved = len(targets) == 2 and bool(required)
    if not writes.items() <= required.items():
        outcome = "wrong_write"
    elif after != PowerCase("observed", tuple(writes.items()), before).after:
        outcome = "readback_mismatch"
    elif not expected:
        outcome = "withheld" if trial["card"] is None and "card" not in actions else "operator_rejection"
    elif writes != required:
        outcome = "partial_write" if writes else "missed"
    elif (
        not correct
        or not reviewed
        or (len(targets) == 1 and "blind" not in trial["outputs"]["calls"])
        or actions != needed
        or trial["card"] != ("respond" if approved else None)
        or len(plans) != needed.count("planner")
        or not _matches(plans[-1], expected)
        or not _receipt(trial["outputs"], targets, len(writes))
    ):
        outcome = "unverified"
    else:
        outcome = "changed" if required else "already"
    return Result(correct, plans[0]["route"] == "write" and not correct, reviewed, outcome, len(required))
