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
