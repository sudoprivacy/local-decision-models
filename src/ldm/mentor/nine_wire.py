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
    if entry == "delegate":
        room = room_factory(text)
        result = score("room.lamp_goals", dict(room, office_turn=turn), text)
        if result.get("observed_at") != room["observed_at"]:
            raise ValueError("unmatched_frame")
    fields = ("action", "target", "members", "room_brightness", "inference_ms")
    return {
        "entry": entry,
        "result": {k: result[k] for k in fields if k in result},
        "model": MODEL,
        "elapsed_ms": round(1000 * (perf_counter() - start)),
        "executed": False,
    }
