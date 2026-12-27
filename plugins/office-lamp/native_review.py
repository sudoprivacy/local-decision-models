"""Opt-in local planner for a supervised turn on the existing employee thread."""

import hashlib
import http.client
import json
import os
import re
import time
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "residential.review_power.v1"
ORIGIN = "http://127.0.0.1:18769"


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


def encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("ascii")


def window(policy):
    # This file can only narrow the site's existing rights. It carries no secret.
    binding = Path(os.environ.get("MOSSWORK_LAMP_BINDING", str(Path.home() / ".mosswork/office-lamp-binding.json")))
    path = binding.with_name("office-native-review.json")
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return None
    record = json.loads(raw, object_pairs_hook=unique)
    if (type(record) is not dict or set(record) != {"binding", "mode", "lamp", "until", "nonce"}
            or record["binding"] != hashlib.sha256(encode(policy)).hexdigest()
            or record["mode"] not in ("preview", "supervised")
            or type(record["until"]) is not int or not 0 < record["until"] - time.time() <= 1800
            or not re.fullmatch("[a-f0-9]{32}", record["nonce"])
            or not isinstance(record["lamp"], str) or not record["lamp"]):
        raise ValueError("inactive trial")
    return record


def provider(model, name, path):
    root = model.root_client
    url = ORIGIN + path
    if (model.model_name.rsplit("/", 1)[-1] != name
            or str(model.openai_api_base).rstrip("/") != url or str(root.base_url).rstrip("/") != url
            or type(root.api_key) is not str or not re.fullmatch("[!-~]{32,512}", root.api_key)):
        raise ValueError("unregistered provider")
    return "Bearer " + root.api_key


def post(model, context, policy, body):
    nine = provider(model, "home-decision-9b", "/v1")
    mentor = context.model_factory.get_chat_model(policy["scene_booking"]["mentor_model"], max_retries=0)
    second = provider(mentor, "scene-mentor", "/booking/v1")
    if nine == second:
        raise ValueError("separate providers required")
    with closing(http.client.HTTPConnection("127.0.0.1", 18769, timeout=16)) as con:
        con.request("POST", "/booking/v1/review-power", body, {
            "Authorization": second, "X-Decision-Authorization": nine, "Content-Type": "application/json",
        })
        response = con.getresponse()
        data = response.read(65537)
        if response.status != 200 or len(data) > 65536:
            raise ValueError("review unavailable")
        return json.loads(data, object_pairs_hook=unique)


def lamps(snapshot):
    by_name = {}
    for row in snapshot["devices"]:
        if row["online"] is not True:
            raise ValueError("offline device")
        if row["product_type"] == 3:
            name = row["display_name"]
            state = row["state"]
            if (type(name) is not str or not name or name in by_name or type(state["power"]) is not bool
                    or type(state["brightness_percent"]) is not int or type(state["color_temperature_kelvin"]) is not int):
                raise ValueError("invalid lamp")
            by_name[name] = [state["power"], state["brightness_percent"], state["color_temperature_kelvin"]]
    if len(by_name) != 4 or snapshot.get("absolute_lamp_power") is not True:
        raise ValueError("incomplete installation")
    return by_name


def current(snapshot):
    observed = datetime.fromisoformat(snapshot["observed_at"])
    if observed.tzinfo is None or not -1 <= (datetime.now(timezone.utc) - observed).total_seconds() <= 15:
        raise ValueError("stale observation")
    return observed


def stable(before, after):
    if (current(after) <= current(before) or lamps(before) != lamps(after)
            or not before.get("lamp_bindings") or before["lamp_bindings"] != after.get("lamp_bindings")):
        return False
    # Motion/lux telemetry may vary. Compare all actuator states and identities.
    def actuators(sample):
        return sorted((d["label"], d["product_type"], d.get("display_name"), encode(d["state"]))
                      for d in sample["devices"] if d["product_type"] != 138)
    return actuators(before) == actuators(after)


def plan(model, context, policy, text, snapshot, record, timings):
    current(snapshot)
    states = lamps(snapshot)
    request = dict(schema=SCHEMA, text=text, request_id=uuid.uuid4().hex,
                   observed_at=snapshot["observed_at"], lamps=states)
    body = encode(request)
    started = time.monotonic()
    reply = post(model, context, policy, body)
    timings["native_review_ms"] = round((time.monotonic() - started) * 1000)
    if (type(reply) is not dict or set(reply) != {"schema", "request_id", "observed_at", "binding", "executed",
                                                  "evidence", "review", "elapsed_ms"}
            or any(reply[k] != request[k] for k in ("schema", "request_id", "observed_at"))
            or reply["binding"] != hashlib.sha256(body).hexdigest() or reply["executed"] is not False
            or type(reply["elapsed_ms"]) is not int or not 0 <= reply["elapsed_ms"] <= 15000):
        raise ValueError("mismatched response")
    timings["native_dgx_ms"] = reply["elapsed_ms"]
    vote = reply["review"]
    if vote is None and reply["evidence"] is None:
        return None
    name = record["lamp"]
    if (type(vote) is not dict or set(vote) != {"power", "target"} or type(vote["power"]) is not bool
            or vote["target"] != name or name not in states or name not in text):
        raise ValueError("out of scope")
    power = vote["power"]
    step = {"设备": name, "动作": "on" if power else "off", "值": None}
    preserve = sorted(n for n in states if n != name and n in text)
    evidence = reply["evidence"]
    if (type(evidence) is not dict or set(evidence) != {"计划", "9B", "路径", "实物写入", "云端调用"}
            or evidence["实物写入"] is not False or evidence["云端调用"] is not False
            or evidence["计划"] != {"步骤": [step], "保持原状": preserve}
            or evidence["路径"] not in ("本地 9B", "本地 9B → 本地 30B 对照")):
        raise ValueError("incomplete proposal")
    first = evidence["9B"]
    named_review = False
    if first["动作"] == "clarify" and first["候选"] is None:
        if evidence["路径"] == "本地 9B":
            raise ValueError("missing role review")
        if "待确认目标" in first or "逐灯复核" in first:
            required = {lamp: "keep" for lamp in preserve}
            required[name] = "turn_on" if power else "turn_off"
            if first.get("待确认目标") != name or first.get("逐灯复核") != required:
                raise ValueError("incomplete role review")
            named_review = True
    elif (first["动作"] != ("turn_on" if power else "turn_off")
          or first["候选"] != {"步骤": [step], "保持原状": []}):
        raise ValueError("conflicting proposal")
    if preserve and evidence["路径"] == "本地 9B":
        raise ValueError("missing preservation check")
    return name, power, preserve, named_review
