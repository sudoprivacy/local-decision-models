"""Opt-in employee rehearsal for opposed power plans. All device I/O is loopback.

By default only the complete-plan response can come from a model. The other
answers are test doubles unless a separate frozen recording is supplied.
Neither mode gives this test access to any installed service.
"""

import json
import time
from types import SimpleNamespace as NS

import pytest
from office_mixed_employee_native import (
    candidate as candidate,
)
from office_mixed_employee_native import (
    employee_fixture,
    install,
    nine_wire,
    provider,
    review_pipe,
    room_model,
    service,
)
from office_pair_resident_native import fixture_site
from office_power_native import _read

pytest_plugins = ["test_absolute_lamp_field"]


def _opinion(goals):
    return dict(
        source="independent_pair",
        goals={n: dict(op="on" if goal else "off", value=None) for n, goal in goals.items()},
    )


def _client(text, goals, frames, *, disagree=False):
    header = dict(mode="advice", model=nine_wire.MODEL, executed=False, inference_ms=27)

    def primary(name, frame, original):
        assert original == text
        if name == "scene.catalog":
            return dict(header, action="delegate", revision=frame["revision"], scene_id=None)
        assert name == "room.lamp_goals"
        return dict(header, target="clarify", action="clarify", observed_at=frame["observed_at"])

    client = room_model(text, False, None, frames, measured=NS(matrix=True, score=primary))
    route = client.invoke

    def invoke(messages, config):
        prefix, raw = messages[0].content.split("\n", 1)
        if prefix != "residential.lamp.observation.v1":
            return route(messages, config)
        assert len(messages) == 2 and messages[1].content == text
        row = json.loads(raw)
        assert set(row) == {"lamp_name", "online", "power"} and row["online"] is True
        name, before = row["lamp_name"], row["power"]
        frames.append(name)
        goal = not goals[name] if disagree else goals[name]
        action = "keep" if goal is before else ("turn_on" if goal else "turn_off")
        return NS(text=json.dumps(dict(header, lamp_name=name, power_before=before, model_action=action)))

    client.invoke = invoke
    return client


def _recorded_client(text, scores, frames, *, contrast=None, cell=None):
    """Replay actual responses. Optional offline member comparison uses distinct, bound recordings."""
    from home_base_member_review import compare

    decision = None

    def opinion(name):
        nonlocal decision
        if contrast is None:
            return scores[name]
        # Nominate members from the independent review, never from the answer key.
        # This branch runs only if the plugin requests a vote after checking the two plans.
        if decision is None:
            readings, quoted, trace = contrast
            members = tuple(scores["pair"]["evidence"]["goals"])

            def recorded(n, state, words):
                trace.append(("whole" if words == text else "excerpt", n))
                return scores[n] if words == text else quoted[(words, n, state)]

            decision = compare(text, readings, members, recorded)
            trace.append(("source", decision.source))
        return decision.opinion(name)

    def primary(name, data, raw):
        assert raw == text
        if name == "scene.catalog":
            assert data["revision"] == scores["scene"]["revision"]
            return scores["scene"]
        assert name == "room.lamp_goals"
        reference = nine_wire.synthetic_room(text)
        if cell is not None:
            from home_base_power_matrix import synthetic_room

            reference = synthetic_room(text, cell)
        devices = [dict(row) for row in data["devices"]]
        for device in devices:
            device.pop("demo_lamp", None)
        assert dict(data, observed_at=reference["observed_at"], devices=devices) == reference
        return dict(scores["room"], observed_at=data["observed_at"])

    client = room_model(text, False, None, frames, measured=NS(matrix=True, score=primary))
    route = client.invoke

    def invoke(messages, config):
        prefix, raw = messages[0].content.split("\n", 1)
        if prefix != "residential.lamp.observation.v1":
            return route(messages, config)
        assert len(messages) == 2 and messages[1].content == text
        item = json.loads(raw)
        name = item["lamp_name"]
        vote = opinion(name)
        assert item == dict(lamp_name=vote["lamp_name"], power=vote["power_before"], online=True)
        assert name == vote["lamp_name"] and vote["executed"] is False
        frames.append(name)
        return NS(text=json.dumps(vote))

    client.invoke = invoke
    return client


def exercise(
    lamp_group,
    request,
    monkeypatch,
    tmp_path,
    candidate,
    *,
    text,
    goals,
    pins,
    review,
    fault=None,
    recorded=None,
    quote_replay=None,
    purpose_veto=None,
    cell=None,
):
    """Use a fixed inventory and a predetermined initial state independent of the answer."""
    from itertools import combinations

    from configure_opposed_power import configure_pairs

    assert len(goals) == 2 and set(goals.values()) == {False, True}
    contrast = None
    if recorded is None:
        assert cell is None
        assert quote_replay is None
        assert purpose_veto is None
        initial = {n: [not goals.get(n, False), 85, 4000] for n in nine_wire.LAMPS}
        if fault in ("initial_on", "initial_off"):
            for n in goals:
                initial[n][0] = fault == "initial_on"
        opinion, allowed = _opinion(goals), [list(goals)]
    else:
        from ldm.mentor import native_power

        query, scores = recorded
        assert fault is None and query["text"] == text and query["pair_only"] is True
        pair = scores["pair"]
        assert all(pair[k] == query[k] for k in ("schema", "request_id", "observed_at"))
        assert pair["binding"] == native_power._binding(query) and pair["review"] is None
        assert query["observed_at"] == scores["room"]["observed_at"]
        assert all(row["executed"] is False for row in scores.values())
        initial = query["lamps"]
        if cell is None:
            assert initial == {n: [i % 2 == 0, 85, 4000] for i, n in enumerate(nine_wire.LAMPS, 1)}
        else:
            from home_base_power_matrix import check_cell

            scores, recorded_quotes = check_cell(text, cell, query, scores)
            if quote_replay is not None:
                assert quote_replay[0] == recorded_quotes
        if quote_replay is not None:
            # Offline only. Never register the comparison protocol or modify a live plugin.
            quoted, trace = quote_replay
            assert not trace
            contrast = ({n: state[0] for n, state in initial.items()}, quoted, trace)
        opinion, allowed = pair["evidence"], list(combinations(nine_wire.LAMPS, 2))
        if purpose_veto is not None:
            # Preserve the original recording. The study may only withhold a nominated pair.
            import hashlib

            digest, veto = purpose_veto
            assert digest == hashlib.sha256(text.encode()).hexdigest() and type(veto) is bool
            if veto:
                assert set(opinion) == {"source", "goals"} and opinion["source"] == "independent_pair"
                opinion = dict(source="independent_pair", reason="not_immediate")
    gateway, legacy, ids, handles, packets, before, server = fixture_site(
        lamp_group, request, monkeypatch, initial, fault=fault
    )
    from office_mixed_native import enroll

    # The current employee profile requires a registered property reader for parallel scene reads.
    enroll(legacy.config, tmp_path, monkeypatch, ids, [NS(wire="l", name="筒灯", old=85, goal=60)])
    path = tmp_path / ".mosswork/office-lamp-binding.json"
    path.parent.mkdir()
    web, native, mix = install(candidate, path, monkeypatch)
    policy, _, original, sample = employee_fixture(
        monkeypatch, tmp_path, web, native, mix, path, gateway, ids, handles, legacy, opposed=True
    )
    assert before == original
    monkeypatch.setattr(web, "current_room_history", lambda *a, **kw: ({}, None))
    monkeypatch.setattr(web, "_schedule_identity", lambda *a, **kw: None)
    posts, frames = [], []
    context = review_pipe(monkeypatch, text, opinion, review, posts, server.server_port, fault)

    def register(mode, prior):
        return configure_pairs(
            tmp_path,
            native,
            web,
            policy,
            sample(),
            allowed,
            mode,
            expected=prior,
            apply=True,
            planner=pins,
        )

    def submit(message):
        client = (
            _client(text, goals, frames, disagree=fault == "member")
            if recorded is None
            else _recorded_client(text, scores, frames, contrast=contrast, cell=cell)
        )
        req = NS(model=client, runtime=NS(control=None))
        result = web._route_room(req, policy, text, message, [], True, {}, {}, time.perf_counter(), context)
        return result.result[0]

    preview = register("preview", None)
    if recorded is not None:
        register("direct", preview)
        result = submit("recorded-message")
        assert frames[:2] == ["residential.scene.catalog.v1", "residential.room.lamp_goals.v1"]
        assert posts in ([], ["pair"], ["pair", "plan"])
        receipt = result.response_metadata.get("office_pair_readback")
        after = _read(gateway, ids)
        assert gateway.mock_commands_sent == len(packets)
        if not packets:
            assert receipt is None and before == after
            if "两盏灯已到位" in result.content:
                assert all(after[n][0] is goal for n, goal in goals.items())
                return "already", len(frames) - 2
            voted = len(frames) > 2 or (contrast is not None and bool(contrast[2]))
            return ("member" if voted else ("room", "pair", "plan")[len(posts)]), len(frames) - 2
        assert len(packets) == 1 and len(frames) == 4 and posts == ["pair", "plan"]
        assert after == before | {n: [goal, 85, 4000] for n, goal in goals.items()}
        changed = {n for n in goals if before[n][0] is not goals[n]}
        assert {r["id"] for r in packets[0]} == {ids[n] for n in changed}
        assert receipt["status"] == "verified" and receipt["at_goal"] == 2
        assert receipt["verified_writes"] == len(changed)
        restore(web, policy, before, after, changed, goals, handles, ids, gateway, packets)
        return "verified", len(frames) - 2

    trial = submit("preview-message")
    assert posts == ["pair", "plan"]
    assert not packets and _read(gateway, ids) == before
    if fault in ("member", "plan"):
        assert "没有发送" in trial.content
        assert len(frames) == (2 if fault == "plan" else 4)
        return
    assert "双灯彩排通过" in trial.content
    assert set(frames[-2:]) == set(goals)
    register("direct", preview)
    response = submit("apply-message")
    assert posts == ["pair", "plan"] * 2
    assert len(packets) == gateway.mock_commands_sent == 1
    intended = {n for n in goals if before[n][0] is not goals[n]}
    assert len(packets[0]) == len(intended)
    assert {v["id"] for v in packets[0]} == {ids[n] for n in intended}
    after = _read(gateway, ids)
    changed = {n for n in goals if after[n][0] != before[n][0]}
    assert after == before | {n: [goals[n], 85, 4000] for n in changed}
    if fault == "partial":
        assert len(changed) == 1 and "请勿重复发送" in response.content
        assert "office_pair_readback" not in response.response_metadata
        # An unsettled ledger must not allow an automatic retry or a second group.
        # Discard this isolated fixture with the partial state still visible.
        assert "已受理" in submit("apply-message").content
        assert "没有重复发送" in submit("new-message").content
        assert len(packets) == 1 and _read(gateway, ids) == after
        return
    else:
        assert changed == intended
        receipt = response.response_metadata["office_pair_readback"]
        assert receipt["status"] == "verified" and receipt["at_goal"] == 2
        assert receipt["verified_writes"] == len(changed)
        assert "已到位" in submit("new-message").content
    assert len(packets) == 1

    restore(web, policy, before, after, changed, goals, handles, ids, gateway, packets)
    # A redelivery after restoration would otherwise look like a fresh change.
    repeated = submit("apply-message")
    assert "已受理" in repeated.content and len(packets) == 2 and _read(gateway, ids) == before


def restore(web, policy, before, after, changed, goals, handles, ids, gateway, packets):
    # The test operator restores exactly the independently observed differences.
    # This is not a second employee instruction or automatic product recovery.
    score = dict(
        mode="advice", model=nine_wire.MODEL, executed=False, action="set_member_power", inference_ms=11
    )
    import importlib

    batch = importlib.import_module("office-lamp.room_batch")
    members = [
        dict(
            name=n,
            before=after[n][0],
            goal=before[n][0],
            message=batch.child_id("reset-group", i),
            handle=handles[n],
        )
        for i, n in enumerate(sorted(goals))
    ]
    # Two opposed goals can start from a uniform pair. Restoration then
    # requires the uniform-group contract, including the unchanged member.
    if len({m["goal"] for m in members}) == 1:
        score["action"] = "turn_on" if members[0]["goal"] else "turn_off"
        for member in members:
            del member["goal"]
    receipts = web.dispatch_lamp_group(policy, "reset-group", "恢复模拟灯初态", members, score)
    assert {item["lamp_name"] for item in receipts if item.get("gateway_ack") is True} == changed
    assert _read(gateway, ids) == before and gateway.mock_commands_sent == len(packets) == 2
    assert {v["id"] for v in packets[1]} == {ids[n] for n in changed}


@pytest.mark.parametrize("fault", [None, "member", "plan", "partial", "initial_on", "initial_off"])
def test_opposed(lamp_group, request, monkeypatch, tmp_path, candidate, fault):
    from ldm.mentor import room_client

    source = tmp_path / "catalog.json"
    source.write_bytes(room_client.catalog_bytes())
    pins = dict(kit="b" * 64, catalog=service.sha(source.read_bytes()))
    text = "打开筒灯，关掉射灯"
    goals = {"筒灯": True, "射灯": False}

    def ask(words):
        assert words == text
        q = service.packet(pins["kit"], pins["catalog"], words, **provider.FLAGS)
        steps = [dict(device="射灯", operation="off"), dict(device="筒灯", operation="on")]
        plan = dict(
            schema="home.turn.experiment.v1",
            mode="advice",
            route="write",
            executed=False,
            inference_ms=23,
            request_binding="9" * 64,
            preserve=[],
            steps=steps[:1] if fault == "plan" else steps,
        )
        return q, dict(
            schema=q["schema"],
            plan=plan,
            cloud=False,
            scheduled=False,
            planner_ms=25,
            batches=1,
            scope_batches=0,
            binding=service.wire.digest([q, plan, 25, 1, 0]),
        )

    review = provider.reviewer(source=source, kit_pin=pins["kit"], catalog_pin=pins["catalog"], ask=ask)
    exercise(
        lamp_group,
        request,
        monkeypatch,
        tmp_path,
        candidate,
        text=text,
        goals=goals,
        pins=pins,
        review=review,
        fault=fault,
    )
