"""Archive joins must never approve half a request or turn a disagreement into a change."""

from copy import deepcopy

import home_base_lamp_keep_audit as audit
import home_base_lamp_turn_plan as lamp
import pytest
from home_base_lamp_mentions import ROLES

from ldm import home_base as h
from ldm.mentor import keep_review, native_power, nine_wire


@pytest.fixture
def inputs():
    names = tuple(nine_wire.LAMPS)
    room = h.Room("办公室", tuple(h.Device(n, "lamp") for n in names))
    target, keep = names[:2]
    text = f"打开{target}，{keep}保持原样"
    plan = lamp.advise(
        room,
        text,
        names,
        tuple(ROLES.index(x) for x in ("on", "preserve", "absent", "absent")),
        now=True,
        expected_binding=lamp.binding(room, text, names),
        elapsed_ms=12.5,
    )
    req = dict(
        schema=keep_review.SCHEMA,
        text=text,
        request_id="b" * 32,
        observed_at="2026-11-09T00:00:00+00:00",
        lamps={n: list(v) for n, *v in audit.baseline()},
    )
    pair = dict(req, schema=native_power.SCHEMA, pair_only=True)
    pair_reply = dict(
        schema=pair["schema"],
        request_id=req["request_id"],
        observed_at=req["observed_at"],
        binding=native_power._binding(pair),
        evidence=dict(
            source="independent_pair",
            goals={target: dict(op="on", value=None), keep: dict(op="preserve", value=None)},
        ),
        elapsed_ms=210,
        executed=False,
        review=None,
    )
    result = dict(
        schema=keep_review.SCHEMA,
        binding=native_power._binding(req),
        executed=False,
        elapsed_ms=250,
        pair=pair_reply,
        blind=dict(target=target, power=True),
    )
    return room, text, names, plan, deepcopy(plan), req, result


def test_agreement_does_not_mutate_history(inputs):
    previous = deepcopy(inputs)
    assert audit.compare(*inputs) == "agreed_change"
    assert previous == inputs
    inputs[4]["steps"][0]["operation"] = "off"
    assert audit.compare(*inputs) == "changed_on_repeat"
    inputs[3]["steps"][0]["operation"] = "off"
    assert audit.compare(*inputs) == "pair_disagreed"
    inputs[-1]["blind"]["power"] = False
    inputs[-1]["pair"]["evidence"]["goals"][inputs[2][0]]["op"] = "off"
    assert audit.compare(*inputs) == "already_at_goal"


def test_missing_agreement(inputs):
    *_, first, second, _, reply = inputs
    reply["blind"] = None
    assert audit.compare(*inputs) == "blind_declined"
    reply["pair"]["evidence"] = dict(source="independent_pair", reason="location")
    assert audit.compare(*inputs) == "pair_declined"
    for row in first, second:
        row.update(route="stop", steps=[], preserve=[])
    assert audit.compare(*inputs) == "no_proposal"


@pytest.mark.parametrize(
    "failure",
    [
        "binding",
        "repeated",
        "pair",
        "other",
        "clock",
        "time",
        "role",
        "swapped",
        "truthy",
        "action",
        "state",
        "plan",
    ],
)
def test_wrong_archive(inputs, failure):
    _, _, names, first, second, req, reply = inputs
    if failure == "binding":
        reply["binding"] = "1" * 64
    if failure == "repeated":
        second["request_binding"] = "2" * 64
    if failure == "pair":
        reply["pair"]["binding"] = "3" * 64
    if failure == "other":
        reply["pair"]["request_id"] = "4" * 32
    if failure == "clock":
        reply["elapsed_ms"] = 209
    if failure == "time":
        first["inference_ms"] = True
    if failure == "role":
        first["preserve"] = []
    if failure == "swapped":
        first["preserve"] = [names[0]]
    if failure == "truthy":
        reply["blind"]["power"] = 1
    if failure == "action":
        first["steps"][0].update(operation="brightness", value=55)
    if failure == "state":
        req["lamps"][names[1]][1] = 90
    if failure == "plan":
        second["executed"] = True
    with pytest.raises(ValueError):
        audit.compare(*inputs)
