"""Capture local MossWork notification and history fetch boundaries with CDP.

One instance per chat page. Connect before navigation. Clear per-turn events
before Enter without losing an already open notification socket's clock.
Only durations and match flags leave the process. No chat bodies or URLs are
written to the report. This observer never submits or retries a command.
"""

import hashlib
import json
from urllib.parse import quote


class ReceiptNetwork:
    def __init__(self, agent, thread, *, port):
        self._agent = agent
        self._thread = thread
        self._socket = f"ws://127.0.0.1:{port}/api/notifications/ws"
        self._history = (f"http://127.0.0.1:{port}/api/agents/{quote(agent, safe='')}"
                         f"/threads/{quote(thread, safe='')}/history")
        self._clocks = {}
        self.reset()

    def reset(self):
        self._pushes = []
        self._requests = {}
        self._invalid = False

    def connect(self, cdp):
        for name, handler in (
            ("webSocketCreated", self.socket),
            ("webSocketWillSendHandshakeRequest", self.handshake),
            ("webSocketFrameReceived", self.frame),
            ("webSocketClosed", self.closed),
            ("requestWillBeSent", self.request),
            ("responseReceived", self.response),
            ("loadingFinished", self.finished),
        ):
            cdp.on("Network." + name, handler)

    def socket(self, event):
        if event["url"].partition("?")[0] == self._socket:
            self._clocks[event["requestId"]] = None

    def handshake(self, event):
        key = event["requestId"]
        if key in self._clocks:
            self._clocks[key] = event["wallTime"] - event["timestamp"]

    def closed(self, event):
        self._clocks.pop(event["requestId"], None)

    def frame(self, event):
        key = event["requestId"]
        if key not in self._clocks:
            return
        try:
            obj = json.loads(event["response"]["payloadData"])
        except (ValueError, KeyError, TypeError):
            return
        if (not isinstance(obj, dict) or obj.get("type") != "dashboard_push"
                or obj.get("thread_id") != self._thread or obj.get("agent_id") != self._agent):
            return
        body, clock = obj.get("text"), self._clocks[key]
        if not isinstance(body, str) or not body.strip() or clock is None:
            self._invalid = True
            return
        self._pushes.append((event["timestamp"], clock, hashlib.sha256(body.encode()).digest()))

    def request(self, event):
        details = event["request"]
        if details["method"] != "GET" or details["url"].partition("?")[0] != self._history:
            return
        key = event["requestId"]
        if key in self._requests or "redirectResponse" in event:
            self._invalid = True
        self._requests[key] = dict(start=event["timestamp"], clock=event["wallTime"] - event["timestamp"])

    def response(self, event):
        row = self._requests.get(event["requestId"])
        if row is None:
            return
        details = event["response"]
        if (details["status"] != 200 or details.get("fromServiceWorker") or details.get("fromDiskCache")
                or details["url"].partition("?")[0] != self._history):
            return
        timing = details.get("timing") or {}
        if timing.get("receiveHeadersEnd", -1) >= 0:
            row["headers"] = timing["requestTime"] + timing["receiveHeadersEnd"] / 1000

    def finished(self, event):
        row = self._requests.get(event["requestId"])
        if row is not None:
            row["end"] = event["timestamp"]

    def result(self, enter_ms, text, message_id, cdp):
        if self._invalid or len(self._pushes) != 1 or not isinstance(text, str):
            return None
        sent, clock, digest = self._pushes[0]
        if digest != hashlib.sha256(text.encode()).digest():
            return None

        def offset(t):
            return round((t + clock) * 1000 - enter_ms)

        pending = [(key, r) for key, r in self._requests.items() if r.get("end", sent) >= sent]
        if len(pending) != 1:
            return None
        (key, row), = pending
        if ("end" not in row or "headers" not in row or abs(clock - row["clock"]) > 0.005
                or not sent <= row["start"] <= row["headers"] <= row["end"]):
            return None
        # Read the already finished response after paint. Never fetch again or
        # export its content. An unrelated refresh is not delivery evidence.
        if (not isinstance(message_id, str) or not message_id.startswith("lamp-readback:")
                or not message_id.removeprefix("lamp-readback:")):
            return None
        body = cdp.send("Network.getResponseBody", {"requestId": key})
        if body.get("base64Encoded") or not body.get("body"):
            return None
        page = json.loads(body["body"])
        if not isinstance(page, dict):
            return None
        page = page.get("data", page)
        if not isinstance(page, dict) or page.get("thread_id") != self._thread:
            return None
        matches = [m for m in page.get("messages", []) if isinstance(m, dict) and m.get("id") == message_id]
        if len(matches) != 1 or matches[0].get("role") != "assistant":
            return None
        # The room history API serializes the stored plain-text AIMessage
        # as one text block. Do not match a substring or discard other blocks.
        content = matches[0].get("content")
        if content != text and content != [{"type": "text", "text": text}]:
            return None
        return dict(matched=True, frame=offset(sent), request=offset(row["start"]),
                    headers=offset(row["headers"]), loaded=offset(row["end"]))
