"""Synthetic inputs only. These tests grant no device access."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import pytest

from ldm.mentor import native_power, nine_wire


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_keep_trial as trial
    import home_base_plan_coverage as coverage

    text = "打开灯带1，灯带2保持原样"
    record = dict(
        text=text,
        room="客厅",
        registered_rooms=["客厅"],
        snapshot=dict(devices=[dict(label=n, product_type=3, state={}) for n in nine_wire.LAMPS]),
    )
    plan = dict(
        schema=trial.turn.VERSION,
        mode="advice",
        executed=False,
        inference_ms=10,
        request_binding=trial.turn.binding(trial._input(record), text),
        route="write",
        steps=[{"device": "灯带1", "operation": "on"}],
        preserve=["灯带2"],
    )
    receipt = dict(
        trial=coverage.PREVIEW_VERSION,
        record=sha256(trial.encoded(record)).hexdigest(),
        explicit_preserve=["灯带2"],
        withdrawn=[],
        plan=plan,
    )
    request = dict(
        schema=native_power.SCHEMA,
        text=text,
        request_id="a" * 32,
        observed_at="2026-01-01T00:00:00+00:00",
        lamps={n: [power, level, k] for n, power, level, k in trial.baseline()},
    )

    def packet(request, evidence):
        reply = {k: request[k] for k in ("schema", "observed_at", "request_id")}
        reply.update(
            binding=native_power._binding(request),
            review=None,
            executed=False,
            elapsed_ms=1,
            evidence=evidence,
        )
        return [request, reply]

    goals = {"灯带1": {"op": "on", "value": None}, "灯带2": {"op": "preserve", "value": None}}
    pair = packet(
        dict(request, request_id="b" * 32, pair_only=True), dict(source="independent_pair", goals=goals)
    )
    original = packet(deepcopy(request), None)
    vote = [sha256(text.encode()).hexdigest(), {"target": "灯带1", "power": True}, 3]
    return trial.compare, [record, receipt, deepcopy(receipt), pair, original, vote]


def test_full_roles_survive_only_on_agreement(study):
    compare, args = study
    before = deepcopy(args)
    verdict = compare(*args)
    assert verdict.agreed and verdict.proposed == verdict.confirmed == ("灯带1", True)
    assert verdict.keep == ("灯带2",) and "灯带" not in repr(verdict)
    assert args == before


@pytest.mark.parametrize(
    "vote", [None, {"target": "灯带2", "power": True}, {"target": "灯带1", "power": False}]
)
def test_blind_cannot_override_or_add_a_target(study, vote):
    compare, args = study
    args[-1][1] = vote
    verdict = compare(*args)
    assert verdict.reason == "blind_declined" and not verdict.confirmed


def test_later_stop_cannot_be_replaced_with_first_vote(study):
    compare, args = study
    args[2]["plan"].update(route="stop", steps=[], preserve=[])
    args[2]["explicit_preserve"] = []
    assert compare(*args).reason == "confirmation_changed"
    args[1] = deepcopy(args[2])
    args[4] = None
    assert compare(*args).reason == "stopped"


def test_pair_disagrees_with_keep(study):
    compare, args = study
    args[3][1]["evidence"]["goals"]["灯带2"]["op"] = "off"
    assert compare(*args).reason == "pair_declined"


@pytest.mark.parametrize(
    "field",
    [
        "id",
        "blind",
        "actor",
        "type",
        "time",
        "role",
        "origin",
        "second",
        "missing",
        "frame",
        "executed",
        "power",
    ],
)
def test_malformed_comparisons_raise(study, field):
    compare, args = study
    record, first, second, pair, ordinary, blind = args
    req, rep = ordinary
    if field == "id":
        req["request_id"] = pair[0]["request_id"]
        rep.update(request_id=req["request_id"], binding=native_power._binding(req))
    elif field == "blind":
        blind[0] = "0" * 64
    elif field == "actor":
        blind[1]["actor"] = "not-a-model-field"
    elif field == "type":
        rep["elapsed_ms"] = True
    elif field == "time":
        req["observed_at"] = "2026-01-01T00:00:00"
        rep.update(observed_at=req["observed_at"], binding=native_power._binding(req))
    elif field == "role":
        first.update(explicit_preserve=[], withdrawn=["灯带2"])
    elif field == "origin":
        record["text"] += "。"
    elif field == "second":
        second["plan"]["request_binding"] = "0" * 64
    elif field == "missing":
        args[4] = None
    elif field == "frame":
        req["lamps"]["灯带1"][0] = 0
        rep["binding"] = native_power._binding(req)
    elif field == "executed":
        rep["executed"] = True
    elif field == "power":
        blind[1]["power"] = 1
    with pytest.raises(ValueError):
        compare(*args)
