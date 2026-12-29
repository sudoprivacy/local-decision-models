"""Synthetic protocol regressions for the three-check kit plus a scope referee."""

from pathlib import Path

import pytest


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_channel_pair as pair

    return pair


TEXT = "打开灯带1，灯带2不用调"
NAMES = ("灯带1", "灯带2")


def reply(m, text=TEXT):
    return {
        "trial": m.channel.alternative.VERSION,
        "channel_consensus": False,
        "plan": dict(
            mode="advice",
            executed=False,
            request_binding=m.channel.turn.binding(m.ROOM, text),
            route="write",
            schema=m.channel.turn.VERSION,
            steps=[dict(device="灯带1", operation="on")],
            preserve=["灯带2"],
            inference_ms=5,
        ),
    }


def test_binding_both_models_to_the_socket(m):
    first, second = "a" * 64, "b" * 64
    candidate = m.identity(first, second)
    assert len(candidate) == 64 and candidate not in (first, second)
    assert candidate != m.identity(second, first)
    assert candidate != m.identity(first, first)
    with pytest.raises(ValueError, match="invalid_preview_digest"):
        m.identity(first, "  ")


@pytest.mark.parametrize("reverse", [False, True])
def test_real_wire_keeps_full_ordered_pair(m, reverse):
    text = "灯带2不用调，打开灯带1" if reverse else TEXT
    names = NAMES[::-1] if reverse else NAMES
    calls = []

    def submit(row):
        calls.append(row)
        assert row["text"] == text and m.channel._input(row) == m.ROOM
        return reply(m, text)

    assert m.propose(text, names, submit) == [["灯带1", "on", None], ["灯带2", "preserve", None]]
    assert len(calls) == 1


@pytest.mark.parametrize(
    "fault", ["channel", "version", "actor", "edited", "stale", "foreign", "incomplete", "action", "names"]
)
def test_malformed_candidate_never_reaches_reviewer(m, fault):
    def submit(row):
        result = reply(m)
        plan = result["plan"]
        if fault == "channel":
            result["channel_consensus"] = True
        elif fault == "version":
            result["trial"] = m.channel.VERSION
        elif fault == "actor":
            result["actor"] = "unexpected"
        elif fault == "edited":
            row["text"] += "。"
        elif fault == "stale":
            plan["request_binding"] = "b" * 64
        elif fault == "foreign":
            plan["steps"][0]["device"] = "筒灯"
        elif fault == "incomplete":
            plan["preserve"] = []
        elif fault == "action":
            plan["executed"] = True
        elif fault == "names":
            pytest.fail("should decline before scoring")
        return result

    with pytest.raises(ValueError):
        m.propose(TEXT, NAMES[::-1] if fault == "names" else NAMES, submit)


@pytest.mark.parametrize("route", ["mentor", "stop"])
def test_abstentions_have_no_immediate_goals(m, route):
    ans = reply(m)
    ans["plan"].update(route=route, steps=[], preserve=[])
    expected = {"route": "mentor"} if route == "mentor" else None
    assert m.propose(TEXT, NAMES, lambda _: ans) == expected


@pytest.mark.parametrize("op", ["brightness", "kelvin"])
def test_limitations_do_not_turn_into_a_partial_command(m, op):
    text = "灯带1调到30%，灯带2调到40%" if op == "brightness" else "灯带1设成3000K，灯带2打开"
    ans = reply(m, text)
    ans["plan"].update(
        steps=[
            dict(device=NAMES[0], operation=op, value=30 if op == "brightness" else 3000),
            dict(device=NAMES[1], operation=op, value=40)
            if op == "brightness"
            else dict(device=NAMES[1], operation="on"),
        ],
        preserve=[],
    )
    assert m.propose(text, NAMES, lambda _: ans) is None
