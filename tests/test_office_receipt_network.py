import json
import sys

import pytest

from scripts.office_receipt_network import ReceiptNetwork
from scripts.report_office_turn_latency import browser_delivery, main
from tests.test_report_office_turn_latency import local_pair, scene_with_question


class Observer:
    def __init__(self):
        self.events = {}
        self.body = dict(thread_id="t", messages=[{
            "id": "lamp-readback:x", "role": "assistant", "content": [{"type": "text", "text": "private body"}],
        }])

    def on(self, key, handler):
        self.events[key] = handler

    def send(self, method, arguments):
        assert method == "Network.getResponseBody" and arguments == {"requestId": "h"}
        return dict(body=json.dumps(self.body), base64Encoded=False)

    def emit(self, name, **kwargs):
        self.events["Network." + name](kwargs)


def capture():
    cdp = Observer()
    net = ReceiptNetwork("a", "t", port=18775)
    net.connect(cdp)
    cdp.emit("webSocketCreated", requestId="ws", url="ws://127.0.0.1:18775/api/notifications/ws?token=secret")
    cdp.emit("webSocketWillSendHandshakeRequest", requestId="ws", timestamp=1.0, wallTime=101.0)
    net.reset()
    for sock, thread in [("ws", "other"), ("wrong", "t"), ("ws", "t")]:
        obj = dict(type="dashboard_push", thread_id=thread, agent_id="a", text="private body")
        cdp.emit("webSocketFrameReceived", requestId=sock, timestamp=2.9, response=dict(payloadData=json.dumps(obj)))
    url = "http://127.0.0.1:18775/api/agents/a/threads/t/history?limit=10"
    for suffix in ("other", ""):
        cdp.emit("requestWillBeSent", requestId="h"+suffix, request=dict(method="GET", url=url.replace("/t/", "/t"+suffix+"/")),
                 timestamp=2.902, wallTime=102.902)
    cdp.emit("responseReceived", requestId="h", response=dict(url=url, status=200,
             timing=dict(requestTime=2.903, receiveHeadersEnd=12)))
    cdp.emit("loadingFinished", requestId="h", timestamp=2.920)
    return net, cdp


def pair():
    net, cdp = capture()
    item = local_pair(scene_with_question())
    for row in item["records"]:
        row["receipt_network"] = net.result(102000, "private body", "lamp-readback:x", cdp)
        row["delivery"] = dict(accepted_at_ms=545, worker=260, session_lock=261, thread_lock=263,
                               access=264, employee=265, agent=266, history=286, checked=287)
    return item


def test_delivery_boundaries_do_not_use_automation_callback_time(tmp_path, monkeypatch, capsys):
    item = pair()
    result = browser_delivery([item])
    assert result["direct"] == result["scene"]
    phases = {k: v["median"] for k, v in result["scene"]["ms"].items()}
    assert phases.pop("read_to_paint") == 170
    assert phases.pop("frame_to_paint") == 50
    assert phases["frame_to_request"] == 2 and phases["request_to_headers"] == 13
    assert phases["headers_to_loaded"] == 5 and phases["loaded_to_paint"] == 30
    assert phases["read_to_worker"] == 25 and phases["append_and_push"] == 68
    assert sum(phases.values()) == 170
    path = tmp_path / "secret.json"
    path.write_text(json.dumps(dict(item, content="private body")))
    monkeypatch.setattr(sys, "argv", ["report", "--browser-delivery", str(path)])
    main()
    out = capsys.readouterr().out
    assert "private" not in out and "secret" not in out and json.loads(out) == result


def test_owner_message_is_a_single_exact_assistant_reply():
    net, cdp = capture()
    message = cdp.body["messages"][0]
    message["content"].append({"type": "text", "text": "extra"})
    assert net.result(102000, "private body", "lamp-readback:x", cdp) is None
    message["content"] = "private body"
    assert net.result(102000, "private body", "lamp-readback:x", cdp)["matched"]
    message["role"] = "user"
    assert net.result(102000, "private body", "lamp-readback:x", cdp) is None


@pytest.mark.parametrize("fault", ["dup", "missing", "late", "time", "stale", "id", "text", "wrong", "reset"])
def test_ambiguous_or_stale_refresh_not_counted(fault):
    net, cdp = capture()
    if fault == "dup":
        net._requests["other"] = dict(net._requests["h"])
    elif fault == "missing":
        del net._requests["h"]["end"]
    elif fault == "late":
        net._requests["h"]["start"] = 2.85
    elif fault == "time":
        net._requests["h"]["clock"] += 0.1
    elif fault == "stale":
        cdp.body["messages"].clear()
    elif fault == "id":
        cdp.body["messages"][0]["id"] += "bad"
    elif fault == "text":
        cdp.body["messages"][0]["content"] = "old"
    elif fault == "wrong":
        cdp.body["thread_id"] = "wrong"
    elif fault == "reset":
        net.reset()
    assert net.result(102000, "private body", "lamp-readback:x", cdp) is None


@pytest.mark.parametrize(("area", "key", "value"), [
    ("delivery", "accepted_at_ms", 200), ("delivery", "worker", 220), ("delivery", "history", 299),
    ("receipt_network", "matched", False), ("receipt_network", "frame", 825),
    ("receipt_network", "loaded", 960), ("receipt_network", "headers", 958),
    ("receipt_network", "request", True),
])
def test_rejects_bad_rows(area, key, value):
    item = pair()
    item["records"][1][area][key] = value
    with pytest.raises(ValueError):
        browser_delivery([item])


@pytest.mark.parametrize("member", [0, 1])
def test_network_ack_can_precede_render_even_when_automation_is_late(member):
    item = pair()
    row = item["records"][member]
    row.update(network_ms={"power_ack": [548]}, frame_ack_ms=[562])
    report = browser_delivery([item])
    assert report["direct"]["ms"] == report["scene"]["ms"]
    assert row["frame_ack_ms"] == [562] and row["progress_ms"] == 561


@pytest.mark.parametrize(("network", "callback"), [
    (None, [550]), ({}, [550]), ({"power_ack": []}, [550]), ({"power_ack": [541, 542]}, [550]),
    ({"power_ack": [539]}, [550]), ({"power_ack": [551]}, [550]), ({"power_ack": [562]}, [563]),
    ({"power_ack": [541]}, [781]), ({"power_ack": [True]}, [550]), ({"power_ack": [541]}, [True]),
    ({"power_ack": [541]}, [549, 550]), ({"power_ack": [541]}, []),
])
def test_malformed_network_ack_does_not_fall_back_to_callback(network, callback):
    item = pair()
    item["records"][0].update(network_ms=network, frame_ack_ms=callback)
    with pytest.raises(ValueError):
        browser_delivery([item])
