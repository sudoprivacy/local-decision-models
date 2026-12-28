from dataclasses import replace
from itertools import product

import pytest

from ldm.mentor import joint_power, scope_concrete, scope_roles

LAMPS = ("床灯", "书灯", "顶灯", "窗灯")
TEXT = "书灯不变，床灯也算在内，其余全打开"


def vote(api, choices):
    rows = api.questions(TEXT, LAMPS)
    calls = []

    def score(inputs):
        calls.append(inputs)
        assert inputs == [(s, q) for s, q, _ in rows]
        assert all(s["用户原话"] == TEXT and "gold" not in q for s, q in inputs)
        return [[int(v == key) for key in keys] for (_, _, keys), v in zip(rows, choices, strict=True)], 2.6

    output = api.score(TEXT, LAMPS, score)
    assert len(calls) == 1 and output.elapsed_ms == 3
    return output


def test_controlled_difference_is_only_the_unmentioned_lamp_question():
    first = scope_roles.questions(TEXT, LAMPS)
    second = scope_concrete.questions(TEXT, LAMPS)
    assert [i for i, (a, b) in enumerate(zip(first, second, strict=True)) if a != b] == [2]
    assert second[2][0]["这个房间所有的灯"] == list(LAMPS)
    assert all(n in second[2][1]["question"] for n in LAMPS[2:])
    assert first[2][2] == second[2][2]
    with pytest.raises(ValueError, match="expected_four_lamps"):
        scope_concrete.questions(TEXT, LAMPS[:3])


@pytest.mark.parametrize("api", [scope_roles, scope_concrete])
@pytest.mark.parametrize("roles", list(product(("include", "preserve"), repeat=3)))
@pytest.mark.parametrize("direction", ["on", "off"])
def test_selected_roles_expand_once_to_the_full_room(api, roles, direction):
    b = vote(api, (*roles, direction))
    plan = api.proposal(TEXT, LAMPS, b)
    expected = {n: direction if roles[min(i, 2)] == "include" else "preserve" for i, n in enumerate(LAMPS)}
    assert plan == (expected if "include" in roles else None)


@pytest.mark.parametrize("api", [scope_roles, scope_concrete])
@pytest.mark.parametrize("index", range(4))
def test_ambiguity_in_any_role_or_direction_blocks_the_plan(api, index):
    args = ["include", "preserve", "include", "off"]
    for invalid in (None, "stop"):
        args[index] = invalid
        b = vote(api, args)
        assert b.votes[index] == invalid
        assert api.proposal(TEXT, LAMPS, b) is None


@pytest.mark.parametrize("api", [scope_roles, scope_concrete])
def test_role_receipt_binds_the_request_input_order_and_kind(api):
    choices = ("preserve", "include", "include", "off")
    b = vote(api, choices)
    assert type(b) is joint_power.Ballot
    other = scope_concrete if api is scope_roles else scope_roles
    for bad in (
        vote(other, choices),
        replace(b, elapsed_ms=True),
        replace(b, votes=choices[:3]),
        replace(b, votes=(*choices[:3], "include")),
    ):
        with pytest.raises(ValueError, match="mismatched_role_ballot"):
            api.proposal(TEXT, LAMPS, bad)
    with pytest.raises(ValueError, match="mismatched_role_ballot"):
        api.proposal(TEXT + "。", LAMPS, b)
    with pytest.raises(ValueError, match="mismatched_role_ballot"):
        api.proposal(TEXT, LAMPS[::-1], b)
