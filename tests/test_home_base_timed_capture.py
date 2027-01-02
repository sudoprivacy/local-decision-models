from copy import deepcopy

import home_base_timed_capture as timed
import pytest
from home_base_prepare import encoded, sha

from ldm.home_base import Device, Room

ROOM = Room("示范间", (Device("甲灯", "lamp"), Device("乙灯", "lamp")))
TEXT = "过一会开甲灯，乙灯不变"


def run(fault=None, *, timing=True, route="mentor"):
    primary = [({"用户原话": TEXT}, {"id": i}) for i in range(4)]
    seen = []

    def score(rows):
        seen.append(deepcopy(rows))
        if fault == "mutate":
            rows[0][0]["用户原话"] = "不同请求"
        return [[1 / len(q["options"])] * len(q["options"]) for _state, q in rows], 1

    def factory(ask):
        def submit(origin, record):
            if fault != "missing":
                answer = ask(primary[::-1] if fault == "first" else deepcopy(primary))
                assert answer == ([1], 9)
            if timing:
                other = "过一会开乙灯，甲灯不变" if fault == "other" else TEXT
                if fault == "repeated":
                    ask(primary)
                timed.timing_vote(ROOM, other, ask)
                if fault == "third":
                    timed.timing_vote(ROOM, TEXT, ask)
            if fault == "record":
                record["text"] = "被修改"
            plan = dict(
                route=route,
                executed=fault == "executed",
                steps=["on"] if fault == "steps" else [],
                preserve=[],
            )
            return plan, 1 if fault == "count" else 1 + int(timing), int(fault == "scope")

        return submit

    binding = sha(encoded(primary))
    plan, observed = timed.replay(
        factory,
        {},
        dict(text=TEXT),
        room=ROOM,
        text=TEXT,
        batch=primary,
        binding=binding,
        answer=([1], 9),
        score=score,
    )
    assert observed == (binding,) + tuple(sha(encoded(rows)) for rows in seen)
    assert len(seen) == int(timing)
    assert plan["route"] == route


def test_single_call_does_not_issue_timing_questions():
    run(timing=False, route="write")


@pytest.mark.parametrize("route", ["mentor", "stop"])
def test_second_call_is_the_original_duration_check(route):
    run(route=route)


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "first",
        "other",
        "repeated",
        "third",
        "mutate",
        "record",
        "executed",
        "steps",
        "count",
        "scope",
    ],
)
def test_invalid_replay(fault):
    with pytest.raises(ValueError):
        run(fault)


def test_timing_followup_can_never_write():
    with pytest.raises(ValueError):
        run(route="write")
