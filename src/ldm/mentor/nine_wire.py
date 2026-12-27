"""Standalone DGX probe. Synthetic inventory, authenticated loopback inference only."""

import json
import re
import uuid
from contextlib import closing
from datetime import datetime, timezone
from http.client import HTTPConnection
from pathlib import Path
from time import perf_counter

LAMPS = {name: f"色温灯{i}" for i, name in enumerate(("灯带1", "筒灯", "灯带2", "射灯"), 1)}
MODEL = "home-decision-9b"


def synthetic_room(text):
    # The state is fixed before any prompt, independent of the requested action.
    devices = [
        dict(
            label=label,
            display_name=name,
            product_type=3,
            online=True,
            state=dict(power=i % 2 == 0, brightness_percent=85, color_temperature_kelvin=4000),
        )
        for i, (name, label) in enumerate(LAMPS.items(), 1)
    ]
    amounts = [
        {"literal": m[0], "value": int(m[1]) if 1 <= int(m[1]) <= 100 else None}
        for m in re.finditer(r"(?<![\d.+\-])([0-9]{1,3})[%％]", text)
    ]
    return dict(
        observed_at=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        devices=devices,
        completed_power_changes=[],
        latest_change=None,
        brightness_request=dict(step_pp=10, amounts=amounts),
        lamp_kelvin_choices={label: [2700, 4000] for label in LAMPS.values()},
    )


def _score(schema, observation, text):
    key = (Path.home() / ".local/share/sudoedge/home-decision-9b/ingress.key").read_text().strip()
    system = f"residential.{schema}.v1\n" + json.dumps(observation, ensure_ascii=False)
    request = {
        "model": MODEL,
        "stream": False,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}],
    }
    with closing(HTTPConnection("127.0.0.1", 26820, timeout=25)) as con:
        con.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(request).encode(),
            {"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        )
        resp = con.getresponse()
        if resp.status != 200:
            raise ValueError(f"status_{resp.status}")
        data = json.loads(resp.read(196608))
    answer = json.loads(data["choices"][0]["message"]["content"])
    if answer.get("model") != MODEL or answer.get("executed") is not False or answer.get("mode") != "advice":
        raise ValueError("invalid_advice")
    return answer


def named_review(text, room, initial, score):
    """Ask 9B about purpose and *each* named lamp, never about a proposed answer."""
    if (
        initial.get("action") != "clarify"
        or initial.get("observed_at") != room["observed_at"]
        or initial.get("request_purpose")
        or any(k in initial for k in ("members", "room_kelvin", "room_brightness", "same_lamp_open"))
    ):
        return None
    names = [name for name in LAMPS if name in text]
    if not 1 <= len(names) <= 2 or initial.get("target") not in [LAMPS[n] for n in names]:
        return None
    states = {}
    for name in names:
        label = LAMPS[name]
        rows = [
            row for row in room["devices"] if row.get("label") == label or row.get("display_name") == name
        ]
        if len(rows) != 1:
            return None
        row = rows[0]
        power = row["state"].get("power")
        if (
            row.get("label") != label
            or row.get("display_name") != name
            or row.get("online") is not True
            or row.get("product_type") != 3
            or type(power) is not bool
        ):
            return None
        states[name] = power

    def ask(schema, data):
        reply = score(schema, data, text)
        if (
            reply.get("model") != MODEL
            or reply.get("mode") != "advice"
            or reply.get("executed") is not False
            or type(reply.get("inference_ms")) is not int
            or reply["inference_ms"] < 0
        ):
            raise ValueError("invalid_named_review")
        return reply

    purpose = ask("request.purpose", {})
    if (purpose.get("purpose"), purpose.get("operation")) != ("operate", "named_power"):
        return None
    decisions = {}
    for name, power in states.items():
        a = ask("lamp.observation", {"lamp_name": name, "online": True, "power": power})
        if a.get("lamp_name") != name or a.get("power_before") is not power:
            raise ValueError("mismatched_named_review")
        decision = a.get("model_action")
        if LAMPS[name] == initial["target"]:
            if decision not in ("keep", "turn_off" if power else "turn_on"):
                return None
        elif decision != "keep":
            return None
        decisions[name] = decision
    return decisions


def run(text, score=_score, *, room_factory=synthetic_room):
    if not isinstance(text, str) or not text.strip() or len(text) > 300:
        raise ValueError("invalid_input")
    start = perf_counter()
    turn = uuid.uuid4().hex
    catalog = {
        "revision": "1" * 64,
        "office_turn": turn,
        "scenes": [{"id": "end", "name": "离场", "description": "登记的收工操作"}],
    }
    result = score("scene.catalog", catalog, text)
    entry = result["action"]
    extra = {}
    if entry == "delegate":
        room = room_factory(text)
        result = score("room.lamp_goals", dict(room, office_turn=turn), text)
        if result.get("observed_at") != room["observed_at"]:
            raise ValueError("unmatched_frame")
        if result["action"] == "clarify" and result.get("target") not in (None, "clarify"):
            votes = named_review(text, room, result, score)
            extra["named_review"] = votes
            if votes and all(v == "keep" for v in votes.values()):
                (row,) = (d for d in room["devices"] if d["label"] == result["target"])
                extra["unchanged_power"] = row["state"]["power"]
    fields = ("action", "target", "members", "room_brightness", "inference_ms")
    return {
        "entry": entry,
        "result": {k: result[k] for k in fields if k in result},
        "model": MODEL,
        "elapsed_ms": round(1000 * (perf_counter() - start)),
        "executed": False,
        **extra,
    }
