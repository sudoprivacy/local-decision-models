"""The experimental bridge can only agree with two independently reviewed room scores."""

import json
from copy import deepcopy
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


def full_room(sample):
    from home_base_keep_session import Turn, service

    old, obs, request, _, calls, _ = sample
    doc = json.loads(old.source.read_bytes())
    sensor = dict(label="探头", product_type=138, state={})
    doc["snapshot"]["devices"].append(sensor)
    obs["devices"].append(dict(sensor, online=True, state=dict(illuminance_lux=32, motion_detected=False)))
    old.source.write_bytes(service.encoded(doc))
    pin = service.sha(old.source.read_bytes())
    turn = Turn(
        old.text, old.room, old.source, pin, old.kit_pin, old.planner, old.reviewer, room_options=True
    )
    return turn, obs, request, calls


def review_stream(turn, frames, planner=None, transform=None):
    import home_base_review_channel as channel

    def exchange(finish):
        frames.append(finish)
        result = keep.evaluate(finish["query"]) if finish["query"] is not None else None
        if transform and result is not None:
            transform(result)
        return dict(
            schema=channel.keep_overlap.SCHEMA,
            binding=native._binding([frames[0], finish, result]),
            review=result,
        )

    return channel.coordinate(
        turn.text,
        turn.kit_pin,
        turn.catalog_pin,
        planner=planner or turn.planner,
        post=frames.append,
        exchange=exchange,
    )


def test_coordinate_original_turn_starts_after_planning_and_before_sampling(sample):
    turn, obs, request, calls = full_room(sample)
    frames = []
    with review_stream(turn, frames) as (plan, review):
        turn.planner, turn.reviewer = plan, review
        assert not frames
        turn.prepare_intent()
        assert len(calls) == len(frames) == 1
        assert set(frames[0]) == {"schema", "id", "text"}
        assert frames[0]["id"] == calls[0]["id"] and frames[0]["text"] == turn.text
        request["observed_at"] = obs["observed_at"] = datetime.now(UTC).isoformat()
        first = turn.score(turn.text, obs)
        assert first["executed"] is False and len(calls) == 1
        turn.pair(request)
        assert turn.agreement(turn.text, obs) == ("灯带1", True, "筒灯")
        fresh = dict(obs, observed_at=datetime.now(UTC).isoformat())
        assert turn.score(turn.text, fresh, confirmation=True)["executed"] is False
    assert len(calls) == len(frames) == 2 and calls[0]["id"] != calls[1]["id"]
    assert frames[1]["query"] == dict(packet(), observed_at=obs["observed_at"])
    with pytest.raises(ValueError, match="unexpected_planning_phase"):
        plan(calls[-1])
    with pytest.raises(ValueError, match="unexpected_review_phase"):
        review(frames[1]["query"])


@pytest.mark.parametrize("fault", ["text", "kit", "mutated", "unbound", "stop", "early_review"])
def test_channel_does_not_start_with_invalid_or_declined_first_plan(sample, fault):
    turn, _, _, calls = full_room(sample)
    frames = []

    def planner(req):
        response = turn.planner(req)
        if fault == "mutated":
            req["text"] += "?"
        if fault == "unbound":
            response["binding"] = "0" * 64
        return response

    req = channel_packet(turn)
    with review_stream(turn, frames, planner) as (plan, review):
        if fault == "stop":
            sample[3].update(route="stop", steps=[], preserve=[])
            assert plan(req)["plan"]["route"] == "stop"
        else:
            if fault == "text":
                req["text"] += "?"
            if fault == "kit":
                req["kit"] = "0" * 64
            with pytest.raises(ValueError):
                review(packet()) if fault == "early_review" else plan(req)
        with pytest.raises(ValueError, match="unexpected_planning_phase"):
            plan(channel_packet(turn))
    assert not frames and len(calls) == int(fault in ("stop", "mutated", "unbound"))


def channel_packet(turn):
    from home_base_room_service import packet as room_packet

    return room_packet(
        turn.kit_pin, turn.catalog_pin, turn.text, registered_names=True, lamp_sets=True, room_options=True
    )


@pytest.mark.parametrize(
    "fault", ["abandon", "wrong_text", "same_id", "binding", "disagree", "late", "replay"]
)
def test_channel_discards_or_consumes_one_review_and_never_retries(sample, fault):
    turn, _, _, calls = full_room(sample)
    frames = []

    def transform(reply):
        if fault == "binding":
            reply["binding"] = "0" * 64
        if fault == "disagree":
            reply["blind"] = None

    with review_stream(turn, frames, transform=transform) as (plan, review):
        req = channel_packet(turn)
        plan(req)
        query = packet()
        if fault == "wrong_text":
            query["text"] += "?"
        if fault == "same_id":
            query["request_id"] = req["id"]
        if fault in ("binding", "wrong_text", "same_id"):
            with pytest.raises(ValueError):
                review(query)
        elif fault != "abandon":
            review(query)
        with pytest.raises(ValueError):
            if fault == "late":
                review(query)
            elif fault == "replay":
                plan(dict(req, id=query["request_id"]))
            else:
                plan(channel_packet(turn))
        with pytest.raises(ValueError, match="unexpected_planning_phase"):
            plan(channel_packet(turn))
    assert len(calls) == 1 and len(frames) == 2 and frames[0]["id"] == frames[1]["id"]
    assert (frames[1]["query"] is None) == (fault in ("abandon", "wrong_text", "same_id"))


def test_prepared_intent_is_not_a_confirmation_or_a_stateful_score(sample):
    turn, obs, request, calls = full_room(sample)
    assert turn.prepare_intent() is None
    assert len(calls) == 1 and "observed_at" not in calls[0] and "lamps" not in calls[0]
    request["observed_at"] = obs["observed_at"] = datetime.now(UTC).isoformat()
    first = turn.score(turn.text, obs)
    assert first["executed"] is False and first["observed_at"] == obs["observed_at"] and len(calls) == 1
    turn.pair(request)
    assert turn.agreement(turn.text, obs).preserve == "筒灯"
    after = dict(obs, observed_at=datetime.now(UTC).isoformat())
    assert turn.score(turn.text, after, confirmation=True)["observed_at"] == after["observed_at"]
    assert len(calls) == 2 and calls[0]["id"] != calls[1]["id"]
    with pytest.raises(ValueError, match="invalid_review_order"):
        turn.prepare_intent()


@pytest.mark.parametrize("fault", ["legacy", "repeated", "earlier", "future", "expired", "text", "confirm"])
def test_prepared_intent_never_reuses_a_sample_or_a_plan(sample, fault, monkeypatch):
    import home_base_keep_session as session

    turn, obs, _, calls = full_room(sample)
    if fault == "legacy":
        turn = sample[0]
    clock = [9.0]
    monkeypatch.setattr(session, "monotonic", lambda: clock[0])
    with pytest.raises(ValueError):
        turn.prepare_intent()
        if fault == "repeated":
            turn.prepare_intent()
        if fault != "earlier":
            obs["observed_at"] = (datetime.now(UTC) + timedelta(seconds=int(fault == "future"))).isoformat()
        if fault == "expired":
            clock[0] += 5.001
        turn.score("其他指令" if fault == "text" else turn.text, obs, confirmation=fault == "confirm")
    with pytest.raises(ValueError, match="invalid_review_order"):
        turn.score(turn.text, obs)
    assert len(calls) == (0 if fault == "legacy" else 1)


def test_expired_first_read_is_rejected_even_if_reviews_agree(sample, monkeypatch):
    import home_base_keep_session as session

    turn, obs, request, _ = full_room(sample)
    turn.score(turn.text, obs)
    turn.pair(request)
    later = datetime.fromisoformat(obs["observed_at"]) + timedelta(seconds=5.001)

    class Clock(datetime):
        @classmethod
        def now(cls, tz):
            return later.astimezone(tz)

    monkeypatch.setattr(session, "datetime", Clock)
    with pytest.raises(ValueError, match="stale_snapshot"):
        turn.agreement(turn.text, obs)
    with pytest.raises(ValueError, match="invalid_review_order"):
        turn.score(turn.text, obs, confirmation=True)


def test_current_room_protocol_must_be_explicit_and_match_both_passes(sample):
    from home_base_keep_session import Turn, service

    turn, obs, request, calls = full_room(sample)
    with pytest.raises(ValueError, match="invalid_session_options"):
        Turn(
            turn.text,
            turn.room,
            turn.source,
            turn.catalog_pin,
            turn.kit_pin,
            turn.planner,
            turn.reviewer,
            room_options=1,
        )
    turn.score(turn.text, obs)
    turn.pair(request)
    assert turn.agreement(turn.text, obs).preserve == "筒灯"
    after = deepcopy(obs)
    after["observed_at"] = datetime.now(UTC).isoformat()
    after["devices"][-1]["state"]["illuminance_lux"] = 31
    assert turn.score(turn.text, after, confirmation=True)["action"] == "turn_on"
    assert len(calls) == 2 and calls[0]["id"] != calls[1]["id"]
    for sent in calls:
        for enabled in (True, False):
            key = service.session_key(
                turn.kit_pin, turn.catalog_pin, registered_names=True, lamp_sets=True, room_options=enabled
            )
            if enabled:
                service._validate(sent, key, lamp_sets=True)
            else:
                with pytest.raises(ValueError):
                    service._validate(sent, key, lamp_sets=True)


@pytest.mark.parametrize(
    "fault", ["missing", "offline", "between", "changed_catalog", "second_offline", "second_channel"]
)
def test_full_room_cannot_fall_back_to_lamps_alone(sample, fault):
    turn, obs, request, calls = full_room(sample)
    if fault == "offline":
        obs["devices"][-1]["online"] = False
    if fault == "missing":
        obs["devices"].pop()
    with pytest.raises(ValueError):
        turn.score(turn.text, obs)
        turn.pair(request)
        if fault == "between":
            obs["devices"][-1]["state"]["illuminance_lux"] = 99
        if fault == "changed_catalog":
            turn.source.write_bytes(turn.source.read_bytes() + b" ")
        turn.agreement(turn.text, obs)
        after = deepcopy(obs)
        after["observed_at"] = datetime.now(UTC).isoformat()
        if fault == "second_offline":
            after["devices"][-1]["online"] = False
        if fault == "second_channel":
            after["devices"][-1].update(product_type=7, state=dict(channel_power={"1": True}))
        turn.score(turn.text, after, confirmation=True)
    assert len(calls) == (2 if fault.startswith("second") else 1)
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


@pytest.mark.parametrize("power", ["on", "off"])
@pytest.mark.parametrize("fault", ["none", "opt_out", "mixed", "changed", "refuse", "wrong", "missing"])
def test_named_group_never_falls_back_to_a_single(sample, monkeypatch, power, fault):
    from home_base_keep_session import Turn
    from test_mentor_keep_review import roles

    old, obs, request, calls = full_room(sample)
    plan = sample[3]
    plan.update(steps=[dict(device=n, operation=power) for n in ("灯带1", "筒灯")], preserve=[])
    if fault == "mixed":
        plan["steps"][1]["operation"] = "off" if power == "on" else "on"
    request["text"] = "灯带1和筒灯都" + ("打开" if power == "on" else "关闭")

    original = native.pair_opinion

    def pair(data):
        reply = original(data)
        if fault == "refuse":
            reply["evidence"] = dict(source="independent_pair", reason="order")
        elif fault == "wrong":
            reply["evidence"] = roles(power, "preserve")
        else:
            reply["evidence"] = roles(power, power)
        return reply

    monkeypatch.setattr(native, "pair_opinion", pair)
    turn = Turn(
        request["text"],
        old.room,
        old.source,
        old.catalog_pin,
        old.kit_pin,
        old.planner,
        old.reviewer,
        room_options=True,
        named_groups=fault != "opt_out",
    )
    result = turn.score(turn.text, obs)
    if fault in ("mixed", "opt_out"):
        assert result["action"] == "hold" and result["target"] is None and turn.stage == "closed"
        return
    assert result["target"] == "group" and result["members"] == ["色温灯1", "色温灯2"]
    assert result["action"] == "turn_" + power and result["executed"] is False
    assert result["group"].startswith("选定灯具/") and result["group"].endswith("/3")
    if fault != "missing":
        turn.pair(request)
    second = dict(obs, observed_at=datetime.now(UTC).isoformat())
    if fault in ("refuse", "wrong", "missing"):
        with pytest.raises(ValueError, match="invalid_review_order"):
            turn.score(turn.text, second, confirmation=True)
        assert len(calls) == 1
    elif fault == "changed":
        second = deepcopy(second)
        state = second["devices"][0]["state"]
        state["power"] = not state["power"]
        with pytest.raises(ValueError, match="changed_confirmation"):
            turn.score(turn.text, second, confirmation=True)
    else:
        assert turn.score(turn.text, second, confirmation=True) == dict(
            result, observed_at=second["observed_at"]
        )
    assert turn.stage == "closed"


def test_selected_group_needs_unique_inventory_and_full_coverage(sample):
    from home_base_collective_session import selected_group

    names = {"A", "B"}
    lamps = [("1", "A"), ("2", "B"), ("3", "C")]
    first = selected_group(names, lamps)
    assert first and selected_group(names, lamps[::-1]) == first
    for invalid in (lamps[:2], lamps[1:], lamps + [("1", "D")], lamps + [("4", "C")]):
        assert selected_group(names, invalid) is None


def test_deadline_source_pin_rejects_other_code(tmp_path):
    import office_keep_deadline as probe

    (tmp_path / "native_review.py").write_bytes(b"raise AssertionError('unexpected import')")
    with pytest.raises(ValueError, match="unexpected_fixture_source"):
        probe.load_sources(tmp_path)


@pytest.mark.parametrize(
    "fault, expected, count",
    [
        ("ok", "verified", 2),
        ("held", "not_applicable", 1),
        ("drift", "unstable", 1),
        ("late", "invalid_initial_age", 1),
        ("future", "invalid_initial_age", 1),
        ("post", "expired", 2),
        ("rejected", "unconfirmed", 2),
        ("wrong_key", "bad_key", 2),
    ],
)
def test_deadline_probe_stops_before_reuse_and_never_exports_receipts(
    sample, fault, expected, count, monkeypatch
):
    from dataclasses import asdict
    from types import SimpleNamespace

    import office_keep_deadline as probe

    turn, obs, _, calls = full_room(sample)
    measured = []
    reads = []
    keys = []
    obs["lamp_bindings"] = {"灯带1": {"bound": True}}

    def capture():
        snap = deepcopy(obs)
        snap["observed_at"] = datetime.now(UTC).isoformat()
        reads.append(snap)
        if len(reads) == 2 and fault == "drift":
            snap["lamp_bindings"]["灯带1"]["bound"] = False
        return snap

    def age(snap):
        measured.append(snap)
        return {"late": 2001, "future": -1}.get(fault, 2001 if fault == "post" and len(measured) > 1 else 5)

    native_fixture = SimpleNamespace(
        SCHEMA=native.SCHEMA,
        lamps=lambda s: sample[2]["lamps"],
        stable=lambda x, y: x["lamp_bindings"] == y["lamp_bindings"],
    )

    def sign(key, fields, context, domain):
        assert key.is_file() and len(key.read_bytes()) == 64
        assert fields["lamp_name"] == "灯带1" and fields["model_action"] == "turn_on"
        keys.append(key)
        return fields

    def bind(key, snap, advice):
        assert key == keys[0] and snap is reads[1]
        if fault == "post":
            raise ValueError("Invalid lamp observation time")
        if fault == "wrong_key":
            raise ValueError("bad_key")
        return dict(observed_at=snap["observed_at"])

    receipts = SimpleNamespace(
        lamp_context=lambda *a: a,
        NAMED_LAMP=b"test",
        sign=sign,
        bind_observation=bind,
        verify_lamp_baseline=lambda key, context, advice, body: body,
    )
    original = turn.planner

    def plan(q):
        if fault == "held" or (fault == "rejected" and calls):
            sample[3].update(route="stop", steps=[], preserve=[])
        return original(q)

    turn.planner = plan
    monkeypatch.setattr(probe, "_age", age)
    if fault == "wrong_key":
        with pytest.raises(ValueError, match="bad_key"):
            probe.measure(turn, capture, native_fixture, receipts)
    else:
        result = probe.measure(turn, capture, native_fixture, receipts)
        assert result.stage == expected
        assert set(asdict(result)) == {"stage", "score_ms", "verify_ms", "age_ms"}
    assert len(calls) == count
    assert len(keys) == int(fault in {"ok", "post", "wrong_key"})
    assert not any(p.exists() for p in keys)
