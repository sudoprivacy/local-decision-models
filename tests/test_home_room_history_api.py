import json
import threading
from http.client import HTTPConnection
from http.server import HTTPServer
from unittest.mock import Mock

import pytest

import home_decision_provider as provider


def observation():
    return {
        "observed_at": "2026-12-10T00:00:00+00:00",
        "devices": [{"label": "A", "product_type": 3, "online": True, "state": {"power": True}}],
        "completed_power_changes": [{"label": "A", "before": False, "after": True}],
        "latest_change": "A",
    }


def messages(obs, raw="恢复办公室演示灯"):
    return [{"role": "system", "content": provider.ROOM_HISTORY_PREFIX + json.dumps(obs)},
            {"role": "user", "content": raw}]


@pytest.mark.parametrize("field,value", [
    ("latest_change", "B"), ("latest_change", []), ("completed_power_changes", None),
    ("completed_power_changes", [{"label": "B", "before": True, "after": False}]),
    ("completed_power_changes", [{"label": "A", "before": True, "after": True}]),
    ("completed_power_changes", [{"label": "A", "before": False, "after": True, "receipt_id": "private"}]),
    ("completed_power_changes", [["unexpected"]]), ("arbitrary", "private"),
])
def test_invalid_history_rejected_before_inference(field, value):
    with pytest.raises(ValueError):
        provider.read_observation(messages({**observation(), field: value}))


def test_messages_and_time_survive_http_request_with_no_device_executor():
    raw = "  撤销上一个已经执行的开关操作  "
    model = object.__new__(provider.Scorer)
    model.choose = Mock(side_effect=[("history", 3), ("now", 2), ("previous", 5), ("previous", 7)])
    with HTTPServer(("127.0.0.1", 0), provider.Handler) as server:
        server.score = model
        server.authorization = b"Bearer test"
        worker = threading.Thread(target=server.handle_request)
        worker.start()
        conn = HTTPConnection(*server.server_address, timeout=4)
        try:
            conn.request("POST", "/v1/chat/completions",
                         json.dumps({"model": provider.MODEL, "messages": messages(observation(), raw)}),
                         {"Authorization": "Bearer test", "Content-Type": "application/json"})
            response = conn.getresponse()
            reply = json.loads(response.read())
            assert response.status == 200, reply
        finally:
            conn.close()
            worker.join(timeout=5)
    advice = json.loads(reply["choices"][0]["message"]["content"])
    assert (advice["target"], advice["target_power"], advice["action"]) == ("A", False, "review_restore")
    assert advice["executed"] is False and advice["inference_ms"] == 17
    assert advice["observed_at"] == observation()["observed_at"]
    assert model.choose.call_args_list[0].args[0]["用户原话"] == raw


def test_v4_adjustment_review_preserves_raw_text_and_remains_advisory(monkeypatch):
    from types import SimpleNamespace
    import home_room_write_intent as adjustment

    raw = "  怎么把窗帘移到指定位置？  "
    model = object.__new__(provider.Scorer)
    model.args = SimpleNamespace(review_room_adjustments=True)
    incoming = observation()

    def select(text, room, completed, latest, choose):
        assert text == raw
        assert room["devices"] == incoming["devices"]
        assert completed == incoming["completed_power_changes"] and latest == "A"
        return {"target": "A", "action": "explain", "about_action": "position", "inference_ms": 4}

    monkeypatch.setattr(adjustment, "select_adjustment_aware_action", select)
    advice = model.observed_room(raw, incoming)
    assert advice["action"] == "explain" and advice["about_action"] == "position"
    assert advice["executed"] is False and advice["observed_at"] == incoming["observed_at"]

def test_v5_keeps_the_declared_step_and_numeric_spans_from_the_original_employee_text():
    raw = "  阅读灯从35%向上加5个百分点。  "
    request = {"step_pp": 10, "amounts": [{"literal": "35%", "value": 35}, {"literal": "5个百分点", "value": 5}]}
    def read(value):
        incoming = [{"role": "system", "content": provider.ROOM_BRIGHTNESS_PREFIX + json.dumps(
            {**observation(), "brightness_request": value})}, {"role": "user", "content": raw}]
        return provider.read_observation(incoming)
    assert read(request)["brightness_request"] == request
    for invalid in (dict(request, step_pp=True), dict(request, step_pp=0),
                    dict(request, amounts=request["amounts"][::-1]),
                    dict(request, amounts=[{"literal": "7个百分点", "value": 7}])):
        with pytest.raises(ValueError):
            read(invalid)


def test_relative_brightness_requires_room_direction_quantity_and_current_lamp():
    from home_room_brightness import ground_brightness
    room = {"devices": [{"label": "A", "product_type": 3, "online": True,
                         "state": {"power": True, "brightness_percent": 40}}]}
    plan = {"target": "A", "action": "brighten", "inference_ms": 2}
    def ground(action, mode, amounts=(), step=10):
        return ground_brightness({**plan, "action": action}, "员工原话", room,
                {"step_pp": step, "amounts": list(amounts)}, lambda *args: (mode, 3))
    assert ground("brighten", "up_default", step=5)["room_brightness"]["goal"] == 45
    assert ground("dim", "up_default")["action"] == "clarify"
    assert ground("brighten", "up_by")["action"] == "clarify"
    assert ground("brighten", "up_default", [{"literal":"20%", "value":20}])["action"] == "clarify"
    room["devices"][0]["state"]["power"] = False
    assert ground("brighten", "up_default") == plan

@pytest.mark.parametrize("votes,expected", [(("power", "power"), "turn_on"), (("power", "other"), "clarify"),
                                            (("other", "power"), "clarify")])
def test_switching_on_a_dark_lamp_requires_agreement_about_power(votes, expected):
    from home_room_brightness import ground_brightness

    room = {"devices": [{"label": "A", "product_type": 3, "online": True, "state": {"power": False}}]}
    raw = "  员工原话  "
    plan = {"target": "A", "action": "turn_on", "inference_ms": 9}

    def pair(first, second):
        assert first[0]["员工原话"] == second[0]["员工原话"] == raw
        assert list(first[2]) == list(reversed(second[2]))
        return iter(votes), 4

    result = ground_brightness(plan, raw, room, {}, None, pair)
    assert result["action"] == expected and result["inference_ms"] == 13
    assert bool(result.get("power_confirmation_required")) == (expected == "clarify")


@pytest.mark.parametrize("checks,expected", [
    (("single", "single", "single"), "brighten"),
    (("other", "single", "single"), "mixed"),
    (("single", "other", "single"), "mixed"),
    (("single", "single", "other"), "mixed"),
    (("single", "single"), "clarify"),
    (("single", "single", "unknown"), "clarify"),
    (("single", "single", "single", "single"), "clarify"),
])
def test_brightness_scope_uses_full_original_request_in_one_batch(monkeypatch, checks, expected):
    from types import SimpleNamespace

    import home_room_request_purpose as purpose

    raw = "  上半句，接着下半句。  "
    snapshot = observation()
    row = snapshot["devices"][0]
    row["display_name"] = "书桌灯"
    row["state"]["brightness_percent"] = 40
    snapshot["brightness_request"] = {"step_pp": 5, "amounts": []}
    select = Mock(return_value={"target": "A", "action": "brighten", "inference_ms": 7})
    monkeypatch.setattr(purpose, "select_room_action", select)
    model = object.__new__(provider.Scorer)
    model.args = SimpleNamespace(score_request_purpose=True, review_brightness_scope=True)
    model.choose = Mock(return_value=("operate", 3))
    model.option_votes = Mock(return_value=(iter(("up_default", *checks)), 13))
    reply = model.observed_room(raw, snapshot)
    model.choose.assert_called_once()
    model.option_votes.assert_called_once()
    questions, role = model.option_votes.call_args.args
    assert role == "default" and len(questions) == 4
    assert all(state["员工原话"] == raw for state, _, _ in questions)
    assert questions[0][0]["网关当前亮度百分比"] == 40
    assert questions[1][0] == questions[2][0] == {"员工原话": raw}
    assert questions[3][0] == {"员工原话": raw, "选中灯具": "书桌灯"}
    assert reply["inference_ms"] == 23 and reply["executed"] is False
    if expected == "brighten":
        assert reply["action"] == "brighten" and reply["target"] == "A"
        assert reply["room_brightness"]["goal"] == 45
    else:
        assert reply["action"] == "clarify" and reply["target"] is None
        assert "room_brightness" not in reply
        assert reply.get("request_purpose") == ("mixed" if expected == "mixed" else None)


def test_brightness_scope_no_adjustment_does_not_consume_speculative_ties():
    from home_room_brightness import ground_brightness

    def votes():
        yield "none"
        raise AssertionError("unrelated speculative vote consumed")

    room = observation()
    room["devices"][0]["state"]["brightness_percent"] = 75
    plan = {"target": "A", "action": "keep", "inference_ms": 3}
    result = ground_brightness(plan, "不动", room, {"step_pp": 5, "amounts": []}, None,
                               brightness_votes=lambda _: (votes(), 11))
    assert result == {**plan, "inference_ms": 14}


@pytest.mark.parametrize("mode", ["up_default", "set"])
def test_inconsistent_brightness_cannot_relabel_a_keep_as_multiple_tasks(mode):
    from home_room_brightness import ground_brightness

    room = observation()
    room["devices"][0]["state"]["brightness_percent"] = 40
    base = {"target": "A", "action": "keep", "inference_ms": 8}
    result = ground_brightness(base, "请打开书桌灯。", room, {"step_pp": 5, "amounts": []}, None,
                               brightness_votes=lambda _: (iter((mode, "other", "other", "single")), 21))
    assert result == {"target": "A", "action": "clarify", "inference_ms": 29}
