"""Local transport checks using only a synthetic room. No network provider or secrets."""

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
