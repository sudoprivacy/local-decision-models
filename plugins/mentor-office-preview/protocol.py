"""A bounded synthetic preview. Never import the device plugin or its binding."""

import hashlib
import http.client
import json
import re
import uuid
from contextlib import closing

ORIGIN = "http://127.0.0.1:18769"
SCHEMA = "residential.review_power.v1"


def unique(items):
    data = dict(items)
    if len(items) != len(data):
        raise ValueError("duplicate field")
    return data


def provider(model, name, suffix):
    client = model.root_client
    if (
        model.model_name.rsplit("/", 1)[-1] != name
        or str(model.openai_api_base).rstrip("/") != ORIGIN + suffix
        or str(client.base_url).rstrip("/") != ORIGIN + suffix
        or type(client.api_key) is not str
        or not re.fullmatch("[!-~]{32,512}", client.api_key)
    ):
        raise ValueError("unexpected provider")
    return "Bearer " + client.api_key


def preview(model, context, mentor_ref, text):
    if (
        type(text) is not str
        or not 0 < len(text) <= 300
        or not text.strip()
        or "<|" in text
        or any(ord(c) < 32 for c in text)
    ):
        raise ValueError("invalid text")
    nine = provider(model, "home-decision-9b", "/v1")
    teacher = context.model_factory.get_chat_model(mentor_ref, max_retries=0)
    mentor = provider(teacher, "scene-mentor", "/booking/v1")
    if nine == mentor:
        raise ValueError("expected separate providers")
    nonce = uuid.uuid4().hex
    fields = dict(schema=SCHEMA, request_id=nonce, synthetic_preview=True, text=text)
    body = json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()
    headers = {"Authorization": mentor, "X-Decision-Authorization": nine, "Content-Type": "application/json"}
    with closing(http.client.HTTPConnection("127.0.0.1", 18769, timeout=16)) as conn:
        conn.request("POST", "/booking/v1/review-power", body, headers)
        response = conn.getresponse()
        raw = response.read(65537)
        if response.status != 200 or len(raw) > 65536:
            raise ValueError("preview unavailable")
    answer = json.loads(raw, object_pairs_hook=unique)
    if (
        type(answer) is not dict
        or set(answer)
        != {
            "schema",
            "request_id",
            "binding",
            "synthetic_preview",
            "executed",
            "scheduled",
            "cloud",
            "message",
        }
        or answer["schema"] != SCHEMA
        or answer["request_id"] != nonce
        or answer["binding"] != hashlib.sha256(body).hexdigest()
        or answer["synthetic_preview"] is not True
        or any(answer[k] is not False for k in ("executed", "scheduled", "cloud"))
        or type(answer["message"]) is not str
        or not answer["message"].startswith("**合成房间 · 仅预览**\n\n")
        or not answer["message"].endswith("未操作设备，未创建预约。")
    ):
        raise ValueError("wrong preview receipt")
    # Keep the original receipt and the distinction visible in the employee UI.
    # Never forward a trial message to the separate control conversation.
    return (
        answer["message"] + "\n\n每次试用都从同一组模拟灯态开始。要控制实物，请在左侧选择「办公室设备助手」。"
    )
