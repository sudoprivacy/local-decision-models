"""Local transport checks using only a synthetic room. No network provider or secrets."""

import io
import json
import socket
from copy import deepcopy
from pathlib import Path

import pytest
from test_home_base_room_kit import contact as contact_fixture
from test_home_base_room_kit import package
from test_home_base_room_kit import pair as pair_fixture
from test_home_base_room_kit import panel as panel_fixture
from test_home_base_room_kit import planner as planner_fixture
from test_home_base_room_kit import prepared as prepared_fixture

contact, panel, planner, prepared, pair = (
    contact_fixture,
    panel_fixture,
    planner_fixture,
    prepared_fixture,
    pair_fixture,
)


@pytest.fixture
def session(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_room_service as app

    path = tmp_path / "only-capabilities.json"
    doc = dict(
        room="样板房",
        registered_rooms=["样板房", "另一间"],
        snapshot=dict(
            devices=[
                dict(label="甲灯", product_type=3, state={}),
                dict(label="乙灯", product_type=3, state={}),
                dict(label="门口面板", product_type=13, state={"channel_power": {"1": None}}),
            ]
        ),
    )
    path.write_bytes(app.encoded(doc))
    return app, path, doc, app.sha(path.read_bytes())


@pytest.mark.parametrize(
    "fault", ["owner", "ids", "params", "reading", "channel", "ambiguous", "empty", "changed"]
)
def test_catalog_is_only_capabilities(session, fault):
    app, path, doc, pin = session
    assert app.catalog(path, pin) == doc
    nodes = doc["snapshot"]["devices"]
    if fault == "owner":
        doc["actor"] = "not-permitted"
    elif fault == "ids":
        nodes[0]["node_id"] = 762
    elif fault == "params":
        doc["snapshot"]["address"] = "local"
    elif fault == "reading":
        nodes[1]["state"]["power"] = False
    elif fault == "channel":
        nodes[2]["state"]["channel_power"]["1"] = False
    elif fault == "ambiguous":
        doc["registered_scenes"] = ["甲 灯"]
    elif fault == "empty":
        doc["registered_rooms"] = []
    else:
        doc["registered_rooms"].append("第三间")
    path.write_bytes(app.encoded(doc))
    with pytest.raises(ValueError):
        app.catalog(path, pin if fault == "changed" else app.sha(path.read_bytes()))


def _exchange(app, handle, request):
    left, right = socket.socketpair()
    with left, right:
        left.settimeout(2)
        app.wire.send(left, request)
        handle(right)
        return app.wire.receive(left)


def test_one_load_multiple_requests_and_guarded_catalog(session, prepared, pair, monkeypatch):
    import home_base_preview_worker as worker

    app, path, doc, catalog_pin = session
    kit, model, root, parent, checks = package(prepared, pair)
    pin = kit.seal(model, root, parent, checks)
    key = app.session_key(pin, catalog_pin)
    loaded, calls, handlers = [], [], []

    def runtime(*_):
        loaded.append(True)

        def score(rows):
            text = rows[0][0]["用户原话"]
            calls.append(text)
            req = dict(doc, text=text)
            questions = kit.room.replay.questions(req, final_state=True)
            assert rows == [(q["state"], q["question"]) for q in questions]
            if text == "改目录时询问甲灯":
                path.write_text("{}")
            return [
                [int(c == choice) * 1.0 for c in q["codes"]]
                for q, choice in zip(questions, ["stop", "stop", "hold"], strict=True)
            ], 2

        return score

    def listen(directory, active, handle, *, seconds, requests):
        assert directory == path.parent and active == key and (seconds, requests) == (60, 5)
        handlers.append(handle)

    monkeypatch.setattr(kit.room.kit.base.replay, "runtime", runtime)
    monkeypatch.setattr(app.wire, "check_owner", lambda *a, **k: None)
    monkeypatch.setattr(app.wire, "check_peer", lambda c: None)
    monkeypatch.setattr(worker, "listen", listen)
    app.serve(path.parent, model, root, pin, path, catalog_pin, seconds=60, requests=5)
    (handle,) = handlers
    req = app.packet(pin, catalog_pin, "打开甲灯")
    for fault in [
        dict(kit="0" * 64),
        dict(schema="other"),
        dict(actor="fake"),
        dict(snapshot={}),
        dict(text="\n"),
        dict(text="<|role|>"),
    ]:
        with pytest.raises(ValueError):
            _exchange(app, handle, req | fault)
    assert not calls
    for text in ("打开甲灯", "关掉乙灯"):
        message = app.packet(pin, catalog_pin, text)
        answer = _exchange(app, handle, message)
        assert app.unpack(message, answer)["plan"]["route"] == "stop"
        assert answer["batches"] == 1 and answer["scheduled"] is answer["cloud"] is False
        assert not ({"record", "votes", "trace", "text", "catalog", "timing"} & answer.keys())
        assert "样板房" not in json.dumps(answer, ensure_ascii=False)
        for other in (req, dict(message, text="不同请求"), dict(message, kit="8" * 64)):
            with pytest.raises(ValueError, match="unbound_room_advice"):
                app.unpack(other, answer)
    assert loaded == [True] and calls == ["打开甲灯", "关掉乙灯"]
    with pytest.raises(ValueError, match="room_changed"):
        _exchange(app, handle, app.packet(pin, catalog_pin, "改目录时询问甲灯"))
    with pytest.raises(ValueError, match="room_changed"):
        _exchange(app, handle, req)
    assert calls == ["打开甲灯", "关掉乙灯", "改目录时询问甲灯"]


def test_parent_pipe_rejects_mismatched_or_duplicate_requests(session, monkeypatch):
    app, path, _, pin = session
    kit = "a" * 64
    modes = dict(registered_names=True, lamp_sets=True)
    key = app.session_key(kit, pin, **modes)
    seen = []
    plan = dict(
        schema="home.turn.experiment.v1",
        mode="advice",
        executed=False,
        inference_ms=9,
        request_binding="0" * 64,
        steps=[],
        route="stop",
        preserve=[],
    )

    def reply(addr, packet):
        assert addr == path.parent / (key[:24] + ".sock")
        seen.append(packet)
        return dict(
            schema=app.SET_SCHEMA,
            binding=app.wire.digest([packet, plan, 12, 1, 0]),
            plan=plan,
            planner_ms=12,
            batches=1,
            scope_batches=0,
            cloud=False,
            scheduled=False,
        )

    def send(data, requests=2):
        source, sink = io.BytesIO(data), io.BytesIO()
        app.relay(source, sink, path.parent, kit, pin, requests=requests, **modes)
        return [json.loads(line) for line in sink.getvalue().splitlines()]

    monkeypatch.setattr(app.wire, "exchange", reply)
    req = app.packet(kit, pin, "甲灯开了吗", **modes)
    raw = app.encoded(req) + b"\n"
    other = app.encoded(app.packet(kit, pin, req["text"], room_options=True, **modes)) + b"\n"
    for bad in (
        raw[:-1],
        b"x" * 8193 + b"\n",
        other,
        b'{"id":"a","id":"b"}\n',
        app.encoded(dict(req, actor="fake")) + b"\n",
    ):
        with pytest.raises(ValueError):
            send(bad)
    with pytest.raises(ValueError):
        send(raw, 0)
    assert not seen
    assert app.unpack(req, send(raw + other, 1)[0])["plan"] == plan
    with pytest.raises(ValueError, match="duplicate_request"):
        send(raw + raw)
    assert seen == [req, req]
    monkeypatch.setattr(app.wire, "exchange", lambda *a: dict(reply(*a), scheduled=True))
    with pytest.raises(ValueError):
        send(raw)


def test_non_executing_complete_plan_and_correspondence(session, monkeypatch):
    app, path, _, pin = session
    first = dict(device="甲灯", operation="brightness", value=60)
    second = dict(device="乙灯", operation="off")
    plan = dict(
        mode="advice",
        executed=False,
        request_binding="0" * 64,
        schema="home.turn.experiment.v1",
        inference_ms=6,
        steps=[first, second],
        route="write",
        preserve=[],
    )
    req = app.packet("f" * 64, pin, "甲灯亮度改成60%，乙灯关掉")

    def wrap(p):
        return dict(
            schema=app.SCHEMA,
            binding=app.wire.digest([req, p, 7, 1]),
            plan=p,
            planner_ms=7,
            batches=1,
            scheduled=False,
            cloud=False,
        )

    answer = wrap(plan)
    assert app.unpack(req, answer)["plan"] == plan
    with pytest.raises(ValueError):
        app.unpack(req, dict(answer, plan=dict(plan, steps=[first])))
    for change in [dict(scheduled=True), dict(cloud=True), dict(batches=True), dict(credential=True)]:
        with pytest.raises(ValueError):
            app.unpack(req, answer | change)
    for change in [
        dict(executed=True),
        dict(route="read"),
        dict(preserve=["乙灯"]),
        dict(route="mentor"),
        dict(steps=[first, first]),
        dict(steps=[first | dict(value=True)]),
        dict(steps=[first | dict(credential=True)]),
        dict(steps=[first | dict(operation="invented")]),
    ]:
        with pytest.raises(ValueError):
            app.unpack(req, wrap(plan | change))
    planned = deepcopy(plan)
    planned.update(preserve=["乙灯"], steps=[first])
    assert app.unpack(req, wrap(planned))["plan"]["preserve"] == ["乙灯"]

    def exchange(sock, msg):
        assert sock == path.parent / (msg["kit"][:24] + ".sock")
        return answer

    monkeypatch.setattr(app.wire, "exchange", exchange)
    with pytest.raises(ValueError, match="unbound_room_advice"):
        app.ask(path.parent, "f" * 64, pin, req["text"])

    def fresh(sock, packet):
        return dict(answer, binding=app.wire.digest([packet, plan, 7, 1]))

    monkeypatch.setattr(app.wire, "exchange", fresh)
    packet, bound = app.ask_with_packet(path.parent, "f" * 64, pin, req["text"], registered_names=True)
    assert app.unpack(packet, bound)["plan"] == plan
    assert packet["kit"] == app.session_key("f" * 64, pin, registered_names=True)
    assert app.ask(path.parent, "f" * 64, pin, req["text"])["plan"] == plan


def test_registered_names_are_session_specific_and_lossless(session):
    app, _, doc, pin = session
    a, b, c = doc["snapshot"]["devices"]
    a.update(label="台灯1", display_name="阅读灯")
    b.update(label="台灯2", display_name="壁灯")
    c.update(label="面板3", display_name="玄关开关")
    original = deepcopy(doc)
    names = app._registered_names(doc)
    text = "台灯2保持原样，台灯1调到45%"
    request = app.packet("f" * 64, pin, text, registered_names=True)
    assert request["kit"] != app.packet("f" * 64, pin, text)["kit"]
    assert app._view(doc, text, None) == (dict(doc, text=text), {})
    view, reverse = app._view(doc, text, names)
    assert view["text"] == text
    assert [row["display_name"] for row in view["snapshot"]["devices"]] == ["台灯1", "台灯2", "玄关开关"]
    assert reverse == {"台灯1": "阅读灯", "台灯2": "壁灯"}
    step = dict(device="台灯1", operation="brightness", value=45)
    plan = dict(
        steps=[step],
        preserve=["台灯2"],
        route="write",
        inference_ms=13,
        request_binding="1" * 64,
        schema="home.turn.experiment.v1",
        executed=False,
        mode="advice",
    )
    projected = app._canonical(plan, reverse)
    assert projected == dict(plan, steps=[dict(step, device="阅读灯")], preserve=["壁灯"])
    assert plan["steps"][0]["device"] == "台灯1" and plan["preserve"] == ["台灯2"]
    assert app._view(doc, "打开台灯10", names)[1] == {}
    assert app._view(doc, "阅读灯关掉，台灯2不用调", names)[1] == {"台灯2": "壁灯"}
    assert app._view(doc, "台灯1打开，再关闭台灯1", names)[1] == {"台灯1": "阅读灯"}
    view, reverse = app._view(doc, "断开面板3第1路触点", names)
    assert reverse == {"面板3": "玄关开关"} and view["snapshot"]["devices"][2]["state"] == c["state"]
    with pytest.raises(ValueError, match="conflicting_device_names"):
        app._view(doc, "打开阅读灯，台灯1不要动", names)
    with pytest.raises(ValueError, match="repeated_target"):
        app._canonical(dict(plan, preserve=["阅读灯"]), reverse={"台灯1": "阅读灯"})
    assert doc == original


@pytest.mark.parametrize("label", ["乙灯", "乙 灯", "另 一间", "阅-读", "入户１"])
def test_registered_names_cannot_steal_another_identity(session, label):
    app, _, doc, _ = session
    doc["registered_scenes"] = ["阅读"]
    doc["snapshot"]["devices"][0].update(label=label, display_name="主灯")
    doc["snapshot"]["devices"][1].update(label="备用灯", display_name="乙灯")
    doc["snapshot"]["devices"][2].update(label="入户1", display_name="玄关开关")
    with pytest.raises(ValueError, match="ambiguous_registered_name"):
        app._registered_names(doc)


def test_registered_names_use_whole_non_overlapping_mentions(session):
    app, _, doc, _ = session
    a, b, _ = doc["snapshot"]["devices"]
    a.update(label="走廊灯", display_name="阅读灯")
    b.update(label="走廊灯带", display_name="壁灯")
    assert app._view(doc, "打开走廊灯带", app._registered_names(doc))[1] == {"走廊灯带": "壁灯"}
    b.update(label="灯带")
    with pytest.raises(ValueError, match="overlapping_names"):
        app._view(doc, "打开走廊灯带", app._registered_names(doc))


@pytest.mark.parametrize(
    "room_options,members",
    [(False, ("灯带1", "灯带2")), (True, ("灯带1", "灯带2")), (True, ("西侧灯带", "东侧灯带"))],
)
def test_group_session_via_sealed_kit(session, prepared, pair, monkeypatch, room_options, members):
    import home_base_lamp_sets as groups
    import home_base_preview_worker as worker
    import home_base_set_session as feature
    from test_home_base_lamp_sets import fake

    app, path, doc, _ = session
    assert app.SET_SCHEMA == feature.VERSION
    a, b, _ = doc["snapshot"]["devices"]
    a.update(label="灯1", display_name=members[0])
    b.update(label="灯2", display_name=members[1])
    path.write_bytes(app.encoded(doc))
    pin = app.sha(path.read_bytes())
    kit, model, root, parent, checks = package(prepared, pair)
    digest = kit.seal(model, root, parent, checks)
    opts = dict(lamp_sets=True, registered_names=True)
    mode = dict(opts, room_options=room_options)
    key = app.session_key(digest, pin, **mode)
    assert key != app.session_key(digest, pin, **opts, room_options=not room_options)
    assert key != app.session_key(digest, pin, registered_names=True)
    sockets = []
    loads = []
    calls = []

    def runtime(*_):
        def score(rows):
            text = rows[0][0]["用户原话"]
            calls.append(text)
            record = dict(doc, text=text)
            pair = groups.project(record, shared_endings=room_options)
            if len(rows) == 1:
                assert rows == [groups.question(record, pair[0], "write")]
                return [[0.9, 0.1]] if "位置" not in text else [[0.4, 0.6]], 5
            if pair:
                family, logical = pair
                questions = kit.room.replay.questions(logical, final_state=True)
                expected = feature.context([(q["state"], q["question"]) for q in questions], family)
                if room_options:
                    expected = feature.room_questions(expected)
                    assert "整组算一个对象" in expected[0][1]["options"][0]
                assert rows == expected
                assert all(q[0]["点名对象"] == {"灯带": "灯组"} for q in rows)
                assert all(q[0]["组内登记名称"] == sorted(members) for q in rows)
                assert all(q[0]["用户原话"] == text for q in rows)
                codes = ["one", "on", "named_now"]
            else:
                questions = kit.room.replay.questions(record, final_state=True)
                assert rows == [(q["state"], q["question"]) for q in questions]
                codes = ["stop", "stop", "hold"]
            return [
                [float(c == want) for c in q["codes"]] for q, want in zip(questions, codes, strict=True)
            ], 12

        loads.append(score)
        return score

    def listen(directory, active, handle, **kw):
        assert active == key
        sockets.append(handle)

    monkeypatch.setattr(kit.room.kit.base.replay, "runtime", runtime)
    monkeypatch.setattr(app.wire, "check_owner", lambda *_a, **_kw: None)
    monkeypatch.setattr(app.wire, "check_peer", lambda c: None)
    monkeypatch.setattr(worker, "listen", listen)
    app.serve(path.parent, model, root, digest, path, pin, seconds=30, requests=10, **mode)
    (handle,) = sockets

    def submit(text):
        message = app.packet(digest, pin, text, **mode)
        return app.unpack(message, _exchange(app, handle, message))

    request = app.packet(digest, pin, "打开所有灯带", **mode)
    with pytest.raises(ValueError):
        _exchange(
            app, handle, app.packet(digest, pin, request["text"], **opts, room_options=not room_options)
        )
    with pytest.raises(ValueError):
        _exchange(app, handle, dict(request, schema=app.SCHEMA))
    assert not calls
    # The synthetic kit includes untrained auxiliary heads. A positive 9B
    # direction alone must not override their refusal or trigger a retry.
    actual = submit(request["text"])
    assert actual["plan"]["route"] == "stop" and actual["scope_batches"] == 0
    assert calls == [request["text"]] and len(loads) == 1
    calls.clear()

    # Isolate the wire with a fixed accepted logical receipt. Both scope
    # outcomes must be enforced after that receipt, using the original text.
    def factory(score):
        def run(record):
            qs = kit.room.replay.questions(record, final_state=True)
            _, ms = score([(row["state"], row["question"]) for row in qs])
            group = "灯带" in [row["label"] for row in record["snapshot"]["devices"]]
            fixture = (
                fake(groups, steps=(("灯带", "on"),))
                if group
                else fake(groups, steps=(), route="stop", choice="stop")
            )
            response = fixture(record)
            response.receipt["plan"]["inference_ms"] = ms
            return kit.Review(response.receipt, response.binding, response.trace, None)

        return run

    handle = app.handler(key, path, pin, feature.build(factory, loads[0], room_options=room_options), **opts)
    reply = submit(request["text"])
    assert reply["plan"]["steps"] == [dict(device=n, operation="on") for n in sorted(members)]
    assert reply["plan"]["inference_ms"] == 17 and reply["plan"]["executed"] is False
    assert (reply["batches"], reply["scope_batches"]) == (1, 1)
    assert len(calls) == 2
    stopped = submit("打开灯带10")
    assert stopped["plan"]["route"] == "stop" and stopped["batches"] == stopped["scope_batches"] == 0
    mixed = submit("所有灯带都开，灯1不动")
    assert mixed["plan"]["abstained"] == "mixed_group_names" and len(calls) == 2
    veto = submit("打开特定位置的灯带")
    assert veto["plan"]["route"] == "stop" and veto["scope_batches"] == 1
    assert veto["plan"]["steps"] == [] and veto["plan"]["abstained"] == "lamp_set_scope_unconfirmed"
    plain = submit("别打开" + members[1])
    assert plain["scope_batches"] == 0 and plain["plan"]["route"] == "stop"
    assert len(calls) == 5 and len(loads) == 1
    for normal, extra in [(1, True), (2, 1), (0, 0), (0, 1), (1, 2)]:
        forged = dict(reply, batches=normal, scope_batches=extra)
        forged["binding"] = app.wire.digest([request, forged["plan"], forged["planner_ms"], normal, extra])
        with pytest.raises(ValueError):
            app.unpack(request, forged)
    path.write_bytes(b"{}")
    with pytest.raises(ValueError, match="room_changed"):
        submit("打开所有灯带")
    assert len(calls) == 5


@pytest.mark.parametrize("registered,sets", [(True, False), (False, True), (False, False)])
def test_option_mode_requires_the_matching_catalog_view(session, registered, sets):
    app, _, _, pin = session
    with pytest.raises(ValueError, match="room_options_require_registered_sets"):
        app.packet("a" * 64, pin, "读数", registered_names=registered, lamp_sets=sets, room_options=True)


@pytest.mark.parametrize("kind", ["scene", "sensor", "lamp"])
def test_room_options_do_not_rewrite_text_or_reorder_actions(session, kind):
    import home_base_set_session as feature

    from ldm import home_base as home

    name = "书房项目"
    room = home.Room("样板房", (home.Device(name, kind),))
    raw = "请说说" + name
    questions = home.questions(room, raw)
    batch = [(q["state"], q["question"]) for q in questions] + [
        ({"用户原话": raw}, {"options": ["甲", "乙"]})
    ]
    original = deepcopy(batch)
    result = feature.room_questions(batch)
    assert batch == original and result[-1] == original[-1]
    for (old, before), (new, after) in zip(batch, result, strict=True):
        assert old == new and new["用户原话"] == raw
        assert len(before["options"]) == len(after["options"])
    if kind == "lamp":
        assert result == original
        return
    row = int(kind == "scene")
    assert result[1 - row] == original[1 - row]
    assert result[row] != original[row]
    batch[row][1]["options"][2] = "不对应的选项"
    with pytest.raises(ValueError, match="room_option_layout"):
        feature.room_questions(batch)


@pytest.mark.parametrize("agree", [True, False])
def test_complement_scope_is_not_a_three_question_planner_batch(session, agree):
    import home_base_lamp_sets as groups
    import home_base_room_kit as kit
    import home_base_set_session as feature
    from test_home_base_lamp_sets import fake, record

    doc = record("壁灯不动，其余的灯都打开", ("左壁灯", "阅读灯", "右壁灯", "台灯"))
    family, _ = groups.project(doc, shared_endings=True)
    first = groups.question(doc, family, "preserve")
    calls = []

    def score(rows):
        calls.append(deepcopy(rows))
        if len(calls) == 1:
            return [[0.8, 0.2]], 4
        assert rows == [first, *groups.complement_questions(first[0])]
        return [[0.9, 0.1], [0.9, 0.1], [0.1, 0.9] if agree else [0.9, 0.1]], 7

    def factory(call):
        def run(logical):
            call([({"用户原话": doc["text"]}, {"options": ["甲", "乙"]})])
            row = fake(groups, (("阅读灯", "on"), ("台灯", "on")), ("壁灯",), "others/on")(logical)
            return kit.Review(row.receipt, row.binding, row.trace, None)

        return run

    plan, batches, scopes = feature.build(factory, score, room_options=True)(doc, doc)
    assert (batches, scopes, len(calls)) == (1, 1, 2)
    if agree:
        assert set(plan["preserve"]) == {"左壁灯", "右壁灯"}
        assert {r["device"] for r in plan["steps"]} == {"阅读灯", "台灯"}
    else:
        assert plan["route"] == "stop" and not plan["steps"]


def test_set_context_changes_only_membership_evidence(session):
    import home_base_lamp_sets as groups
    import home_base_set_session as feature

    raw = "请打开两条灯带，桌灯不用调"
    state = {"房间": "测试间", "用户原话": raw, "点名对象": {"灯带": "灯", "桌灯": "灯"}}
    task = {"kind": "choice", "options": ["开", "关"], "question": "调哪一个？"}
    batch = [(state, task), ({"用户原话": raw}, task)]
    old = deepcopy(batch)
    augmented = feature.context(batch, groups.Family("灯带", ("灯带1", "灯带2")))
    assert batch == old and len(augmented) == len(batch)
    first, second = augmented
    assert first[1] == task and second == batch[1]
    assert first[0]["用户原话"] == raw and first[0]["点名对象"] == {"灯带": "灯组", "桌灯": "灯"}
    assert first[0]["组内登记名称"] == ["灯带1", "灯带2"]
    assert "gold" not in first[1]
    first[0]["点名对象"].clear()
    assert batch == old


def test_set_does_not_retry_a_changed_question(session):
    import home_base_set_session as feature

    _, _, doc, _ = session
    doc["snapshot"]["devices"][0].update(display_name="壁灯1")
    doc["snapshot"]["devices"][1].update(display_name="壁灯2")
    calls = []

    def factory(score):
        return lambda record: score([({"点名对象": {"壁灯": "灯"}, "用户原话": record["text"]}, {})])

    def mutate(batch):
        calls.append(1)
        batch[0][0]["用户原话"] = "不同输入"
        return [[0.4, 0.6]], 1

    before = deepcopy(doc)
    with pytest.raises(ValueError, match="mutated_group_question"):
        feature.build(factory, mutate)(doc, dict(doc, text="打开所有壁灯"))
    assert doc == before and calls == [1]
