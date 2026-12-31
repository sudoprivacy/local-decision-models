"""The experimental bridge can only agree with two independently reviewed room scores."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from test_mentor_keep_review import keep, native, packet, stub


@pytest.fixture
def sample(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_keep_session as session

    service = session.service
    seen = stub(monkeypatch)
    query = keep._request(packet())
    observation = session.nine_wire.synthetic_room(query["text"])
    query["observed_at"] = observation["observed_at"] = (datetime.now(UTC) - timedelta(seconds=1)).isoformat()
    doc = dict(
        room="书房",
        registered_rooms=["书房"],
        snapshot=dict(
            devices=[
                dict(label=d["label"], display_name=d["display_name"], product_type=3, state={})
                for d in observation["devices"]
            ]
        ),
    )
    path = tmp_path / "room.json"
    path.write_bytes(service.encoded(doc))
    pin = service.sha(path.read_bytes())
    plan = dict(
        schema="home.turn.experiment.v1",
        mode="advice",
        executed=False,
        request_binding="c" * 64,
        inference_ms=81,
        route="write",
        steps=[dict(device="灯带1", operation="on")],
        preserve=["筒灯"],
    )
    requests = []

    def planner(req):
        requests.append(req)
        assert req["text"] == query["text"]
        return dict(
            schema=req["schema"],
            plan=plan,
            cloud=False,
            scheduled=False,
            planner_ms=82,
            batches=1,
            scope_batches=0,
            binding=service.wire.digest([req, plan, 82, 1, 0]),
        )

    turn = session.Turn(query["text"], doc["room"], path, pin, "b" * 64, planner, keep.evaluate)
    return turn, observation, query, plan, requests, seen


def test_two_scores_with_unchanged_goals_are_still_only_advice(sample):
    turn, obs, request, _, calls, reviews = sample
    first = turn.score(turn.text, obs)
    assert first["target"] == "色温灯1" and first["action"] == "turn_on" and first["executed"] is False
    pair = turn.pair(request)
    assert pair["binding"] == native._binding(request) and pair["executed"] is False
    assert turn.agreement(turn.text, obs) == ("灯带1", True, "筒灯")
    after = dict(obs, observed_at=datetime.now(UTC).isoformat())
    result = turn.score(turn.text, after, confirmation=True)
    assert result == dict(first, observed_at=after["observed_at"])
    assert len(calls) == 2 and calls[0]["id"] != calls[1]["id"] and reviews == [turn.text]
    with pytest.raises(ValueError, match="invalid_review_order"):
        turn.score(turn.text, after, confirmation=True)


@pytest.mark.parametrize(
    "fault",
    ["blind", "pair", "binding", "changed", "mutated", "same_frame", "new_target", "second_stop", "stale"],
)
def test_failed_confirmation_cannot_be_reused(sample, monkeypatch, fault):
    turn, obs, request, plan, calls, _ = sample
    turn.score(turn.text, obs)
    if fault == "blind":
        monkeypatch.setattr(native, "_blind", lambda _: dict(target="筒灯", power=True))
    if fault == "pair":
        request["lamps"]["射灯"][0] = False
        with pytest.raises(ValueError, match="different_review_sample"):
            turn.pair(request)
    else:
        turn.pair(request)
        opinion = turn.agreement(turn.text, obs)
        if fault == "blind":
            assert opinion is None
        else:
            assert opinion is not None
            after = dict(obs, observed_at=datetime.now(UTC).isoformat())
            if fault == "changed":
                after["devices"][-1]["state"]["brightness_percent"] = 72
            elif fault == "binding":
                plan["request_binding"] = "0" * 64
            elif fault == "same_frame":
                after = obs
            elif fault == "new_target":
                plan.update(steps=[dict(device="筒灯", operation="on")], preserve=["灯带1"])
            elif fault == "stale":
                after["observed_at"] = (datetime.now(UTC) - timedelta(seconds=9)).isoformat()
            elif fault == "mutated":
                original = turn.planner

                def mutate(q):
                    answer = original(q)
                    q["text"] = "其他请求"
                    return answer

                turn.planner = mutate
            elif fault == "second_stop":
                plan.update(route="stop", steps=[], preserve=[])
            if fault == "second_stop":
                assert turn.score(turn.text, after, confirmation=True)["action"] == "hold"
            else:
                with pytest.raises(ValueError):
                    turn.score(turn.text, after, confirmation=True)
    assert len(calls) <= 2
    with pytest.raises(ValueError, match="invalid_review_order"):
        turn.score(turn.text, obs, confirmation=True)


@pytest.mark.parametrize("fault", ["missing", "pair", "mentor", "level", "delay"])
def test_never_pass_a_subset_as_one_power_answer(sample, fault):
    turn, obs, _, plan, _, reviews = sample
    if fault == "missing":
        plan["preserve"] = []
    elif fault == "pair":
        plan["preserve"] = []
        plan["steps"].append(dict(device="筒灯", operation="off"))
    elif fault == "mentor":
        plan.update(route="mentor", steps=[], preserve=[])
    elif fault == "level":
        plan["steps"][0].update(operation="brightness", value=40)
    else:
        turn.text = "过三分钟" + turn.text
        sample[2]["text"] = turn.text
    assert turn.score(turn.text, obs)["action"] == "hold"
    assert not reviews and turn.stage == "closed"
