import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "preview", Path(__file__).resolve().parents[1] / "scripts/home_decision_provider.py"
)
preview = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preview)


@pytest.mark.parametrize("enabled,text,count,reuse", [
    (False, "收工", 1, False), (True, "收工", 1, True), (True, "收工", 2, True),
    (True, "收工", 3, False), (True, "请收工", 1, False), (True, "收工 ", 2, False),
])
def test_step_reuse_preserves_fresh_ordered_questions_and_votes(monkeypatch, enabled, text, count, reuse):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from home_registered_scene import scene_step_options, validate_scene_steps

    scorer = object.__new__(preview.Scorer)
    scorer.args = SimpleNamespace(reuse_title_steps=enabled)
    scene = {"id": "e1", "name": "收工", "description": "关灯"}
    steps = [{"label": f"灯{i}", "property": "power", "channel": None, "before": True, "goal": False}
             for i in range(count)]
    calls = []

    def votes(specs, role, **kwargs):
        assert specs == scene_step_options(text, frame)
        assert role == "default" and kwargs == ({"scene_steps": True} if reuse else {})
        calls.append(specs)
        return iter([action] * count), len(calls)

    scorer.option_votes = votes
    for i, action in enumerate(("turn_off", "keep", "clarify", "turn_on")):
        if i == 2:
            steps = list(reversed(steps))
        if i == 3:
            steps = [dict(item, before=False, goal=True) for item in steps]
        frame = {"scene": scene, "revision": str(i) * 64, "observed_at": f"t{i}", "steps": steps}
        validate_scene_steps(frame)
        result = scorer.score_scene_steps(text, frame)
        assert result["steps"] == [dict(item, action=action) for item in steps]
        assert result["inference_ms"] == i + 1 and result["executed"] is False
        assert result["observed_at"] == f"t{i}" and result["revision"] == str(i) * 64
    assert calls[0] == calls[1] and calls[0] != calls[-1]
    if count > 1:
        assert calls[1] != calls[2]


def test_tie_in_second_step_discards_entire_vote(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    scorer = object.__new__(preview.Scorer)
    scorer.args = SimpleNamespace(reuse_title_steps=True)
    frame = {"revision": "a" * 64, "observed_at": "now",
             "scene": {"id": "e1", "name": "收工", "description": "关灯"},
             "steps": [{"label": f"灯{i}", "property": "power", "channel": None, "before": True, "goal": False}
                       for i in range(2)]}

    def tied():
        yield "turn_off"
        raise preview.TiedDecision(2)

    scorer.option_votes = lambda *a, **k: (tied(), 2)
    result = scorer.score_scene_steps("收工", frame)
    assert result["steps"] == [] and result["executed"] is False


@pytest.mark.parametrize("enabled,multiple,text,expected", [
    (True, False, "收工", True),
    (False, False, "收工", False),
    (True, True, "收工", False),
    (True, False, "请问收工是指什么", False),
    (True, False, "等下收工", False),
    (True, False, "收工 ", False),
])
def test_title_reuse_only_schedules_exact_single_catalog(monkeypatch, enabled, multiple, text, expected):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    scorer = object.__new__(preview.Scorer)
    scorer.args = SimpleNamespace(scene_intent_adapter="fixture", reuse_scene_titles=enabled)
    entry = {"id": "e1", "name": "收工", "description": "关灯"}
    other = {"id": "e2", "name": "到达", "description": "开灯"}
    catalog = {"revision": "b" * 64, "scenes": [entry, other] if multiple else [entry]}
    calls = []

    def vote(specs, role, **opts):
        (state, _, options), = specs
        assert state["用户原话"] == text
        calls.append((role, opts))
        chosen = True if role == "scene_intent" else "e1"
        assert chosen in options
        return iter([chosen]), 7

    scorer.option_votes = vote
    result = scorer.registered_scene(text, catalog)
    assert result["action"] == "run_scene" and result["inference_ms"] == 14 and result["executed"] is False
    opt = {"scene_title": True} if expected else {}
    assert calls == [("scene_intent", opt), ("default", opt)]


@pytest.mark.parametrize("second", ["operate", "passive"])
def test_name_review_still_requires_both_votes_on_repeat(monkeypatch, second):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    scorer = object.__new__(preview.Scorer)
    scorer.args = SimpleNamespace(purpose_adapter="fixture", reuse_scene_titles=True)
    frame = {"scene": {"id": "e1", "name": "收工", "description": "关灯"}, "revision": "b" * 64}
    calls = []

    def vote(specs, role, **opts):
        assert len(specs) == 2 and role == "purpose" and opts == {"scene_title": True}
        assert all(state["员工原话"] == "收工" for state, _, _ in specs)
        calls.append(role)
        return iter(("operate", second)), 9

    scorer.option_votes = vote
    for _ in range(2):
        result = scorer.review_scene_name("收工", frame)
        assert result["purpose"] == ("operate" if second == "operate" else "unresolved")
        assert result["executed"] is False
    with pytest.raises(ValueError):
        scorer.review_scene_name("不要收工", frame)
    assert len(calls) == 2


@pytest.mark.parametrize("choice", ["operate", "read", "rule", "hold", "tie"])
def test_title_hint_scores_the_unchanged_standalone_question(monkeypatch, choice):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from home_room_request_purpose import purpose_question

    scorer = object.__new__(preview.Scorer)
    calls = []
    raw = "收工"
    state, question, choices = purpose_question(raw)

    def scores(specs, role, **options):
        assert specs == ((state, question, choices),)
        assert role == "purpose" and options == {"scene_title": True}
        calls.append("score")
        probs = ([1 / len(choices)] * len(choices) if choice == "tie"
                 else [float(answer == choice) for answer in choices])
        return iter([probs]), 7

    def original(received, frame, actions, *, require_full_input, purpose):
        assert received == state and require_full_input and purpose
        operation = {"operate": "primary_on", "read": "primary_state"}[choice]
        assert frame["question"] != question and operation in actions
        calls.append("followup")
        return operation, 9

    scorer.option_scores, scorer.choose = scores, original
    result = scorer.request_purpose(raw, scene_title=True)
    followup = choice in ("operate", "read")
    assert calls == (["score", "followup"] if followup else ["score"])
    assert result["purpose"] == ("clarify" if choice == "tie" else choice)
    assert result["operation"] == {"tie": "unsupported", "read": "primary_state",
                                   "operate": "primary_on"}.get(choice, choice)
    assert result["inference_ms"] == (16 if followup else 7)
    assert result["executed"] is False


@pytest.mark.parametrize("case", [
    "match", "off", "expired", "typo", "space", "interposed", "unselected", "multiple", "wrong_id",
])
def test_title_hint_is_only_for_the_immediate_matching_purpose_post(monkeypatch, case):
    import http.client
    import json
    from http.server import HTTPServer
    from threading import Thread
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    seen = []
    text = "收工"
    catalog = {"revision": "7" * 64, "scenes": [{"id": "r1", "name": text, "description": "关灯"}]}
    if case == "multiple":
        catalog["scenes"].append({"id": "r2", "name": "上班", "description": "开灯"})

    def purpose(raw, *, scene_title=False):
        seen.append((raw, scene_title))
        return {"purpose": "hold", "executed": False}

    def registered(raw, frame):
        assert frame == catalog
        return {"action": "run_scene" if case != "unselected" else "delegate",
                "scene_id": "r2" if case == "wrong_id" else "r1", "executed": False}

    with HTTPServer(("127.0.0.1", 0), preview.Handler) as server:
        server.authorization = b"Bearer test"
        server.score = SimpleNamespace(args=SimpleNamespace(reuse_title_purpose=case != "off"),
                                       registered_scene=registered, request_purpose=purpose)

        def post(prefix, data, raw, status=200):
            msg = [{"role": "system", "content": prefix + json.dumps(data)}, {"role": "user", "content": raw}]
            conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            server.timeout = 5
            worker = Thread(target=server.handle_request)
            worker.start()
            try:
                conn.request("POST", "/v1/chat/completions", json.dumps(dict(messages=msg, model=preview.MODEL)),
                             {"Authorization": "Bearer test", "Content-Type": "application/json"})
                response = conn.getresponse()
                assert response.status == status
                response.read()
            finally:
                conn.close()
                worker.join(6)
                assert not worker.is_alive()

        requested = text + (" " if case == "space" else "")
        post(preview.SCENE_CATALOG_PREFIX, catalog, requested)
        if case == "expired":
            server.title_hint = 0, server.title_hint[1]
        if case == "interposed":
            post(preview.REQUEST_PURPOSE_PREFIX, {"unexpected": True}, text, 400)
        if case == "typo":
            requested += "吗"
        post(preview.REQUEST_PURPOSE_PREFIX, {}, requested)
        post(preview.REQUEST_PURPOSE_PREFIX, {}, text)
        assert seen == [(requested, case == "match"), (text, False)]
        assert server.title_hint is None


@pytest.mark.parametrize("case", [
    "hold", "no_reuse", "operate", "read", "unresolved", "delegate", "clarify_scene",
    "wrong_token", "no_token", "bool_version", "wrong_text", "multiple", "bad_review",
])
def test_correlated_title_asks_the_original_questions_inside_only_one_post(monkeypatch, case):
    import http.client
    import json
    from http.server import HTTPServer
    from threading import Thread
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    title = "闭馆"
    entry = {"id": "after", "name": title, "description": "关灯"}
    catalog = dict(revision="a" * 64, scenes=[entry])
    payload = dict(catalog, office_turn="b" * 32, office_title_checks="v1")
    raw = title
    if case == "no_token":
        del payload["office_turn"]
    elif case == "wrong_token":
        payload["office_turn"] = "x"
    elif case == "bool_version":
        payload["office_title_checks"] = True
    elif case == "multiple":
        payload["scenes"] = [entry, {"id": "before", "name": "开馆", "description": "开灯"}]
    elif case == "wrong_text":
        raw += "吗"
    seen = []
    common = dict(mode="advice", model=preview.MODEL, executed=False, inference_ms=7)

    def first(text, frame):
        assert text == title and frame == catalog
        seen.append("catalog")
        action = case if case in ("delegate", "clarify_scene") else "run_scene"
        return dict(common, revision=catalog["revision"], action=action,
                    scene_id=entry["id"] if action == "run_scene" else None)

    def purpose(text, *, scene_title=False):
        assert text == title and scene_title is (case != "no_reuse")
        seen.append("purpose")
        return dict(common, purpose=case if case in ("read", "operate") else "hold", operation="other")

    def review(text, frame):
        assert text == title and frame == {"revision": catalog["revision"], "scene": entry}
        seen.append("name")
        if case == "bad_review":
            raise RuntimeError("unavailable")
        return dict(common, purpose="unresolved" if case == "unresolved" else "operate",
                    scene_id=entry["id"], revision=catalog["revision"])

    with HTTPServer(("127.0.0.1", 0), preview.Handler) as server:
        server.authorization = b"Bearer test"
        server.score = SimpleNamespace(args=SimpleNamespace(reuse_title_purpose=case != "no_reuse"),
                                       registered_scene=first, request_purpose=purpose, review_scene_name=review)
        server.timeout = 5
        task = Thread(target=server.handle_request)
        task.start()
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        try:
            messages = [dict(role="system", content=preview.SCENE_CATALOG_PREFIX + json.dumps(payload)),
                        dict(role="user", content=raw)]
            conn.request("POST", "/v1/chat/completions", json.dumps(dict(model=preview.MODEL, messages=messages)),
                         {"Authorization": "Bearer test", "Content-Type": "application/json"})
            response = conn.getresponse()
            data = json.loads(response.read())
        finally:
            conn.close()
            task.join(6)
        assert not task.is_alive() and server.title_hint is None and server.pending_purpose is None
    if case in ("no_token", "wrong_token", "bool_version", "multiple", "wrong_text"):
        assert response.status == 400 and seen == []
    elif case == "bad_review":
        assert response.status == 503 and seen == ["catalog", "purpose", "name"] and "choices" not in data
    else:
        assert response.status == 200
        reply = json.loads(data["choices"][0]["message"]["content"])
        if case in ("delegate", "clarify_scene"):
            assert seen == ["catalog"] and "title_checks" not in reply
        else:
            checks = reply["title_checks"]
            assert checks["office_turn"] == payload["office_turn"] and checks["purpose"]["executed"] is False
            if case in ("read", "operate"):
                assert seen == ["catalog", "purpose"] and checks["name_review"] is None
            else:
                assert seen == ["catalog", "purpose", "name"]
                assert checks["name_review"]["purpose"] == ("unresolved" if case == "unresolved" else "operate")
