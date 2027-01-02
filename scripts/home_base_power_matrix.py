"""Bound, synthetic four-state replays for opposed lamp proposals.

No query is authorized or submitted by this module. The two power bits
refer to sorted names, never to the expected actions or the utterance order.
"""

from __future__ import annotations

import re
from datetime import datetime

from home_base_member_review import _mentions, _vote, excerpts

from ldm.mentor import native_power, nine_wire


def pair(text):
    if type(text) is not str or not 1 <= len(text) <= 300:
        raise ValueError("invalid_matrix_text")
    names = sorted(_mentions(text, nine_wire.LAMPS))
    if len(names) != 2 or names[0] == names[1]:
        raise ValueError("expected_two_distinct_lamps")
    return tuple(names)


def synthetic_room(text, cell):
    if type(cell) is not int or not 0 <= cell <= 3:
        raise ValueError("invalid_power_cell")
    powers = {n: bool(cell & (1 << i)) for i, n in enumerate(pair(text))}
    room = nine_wire.synthetic_room(text)
    for device in room["devices"]:
        name = device["display_name"]
        if name in powers:
            device["state"]["power"] = powers[name]
    return room


def lamp_states(room):
    keys = ("power", "brightness_percent", "color_temperature_kelvin")
    return {d["display_name"]: [d["state"][k] for k in keys] for d in room["devices"]}


def check_cell(text, cell, query, scores):
    """Verify the capture before an isolated replay, including unused opinions."""
    expected = lamp_states(synthetic_room(text, cell))
    if (
        type(query) is not dict
        or set(query) != {"schema", "request_id", "text", "lamps", "observed_at", "pair_only"}
        or query["schema"] != native_power.SCHEMA
        or type(query["request_id"]) is not str
        or not re.fullmatch("[0-9a-f]{32}", query["request_id"])
        or type(query["observed_at"]) is not str
        or datetime.fromisoformat(query["observed_at"]).tzinfo is None
        or query["text"] != text
        or query["pair_only"] is not True
        or type(query["lamps"]) is not dict
        or query["lamps"] != expected
        or any(
            type(state[0]) is not bool or type(state[1]) is not int or type(state[2]) is not int
            for state in query["lamps"].values()
        )
    ):
        raise ValueError("wrong_power_cell")

    names = pair(text)
    parts = excerpts(text, expected)
    keys = {"scene", "room", "pair", *names, *("excerpt:" + n for n in parts)}
    if (
        type(scores) is not dict
        or set(scores) != keys
        or any(type(v) is not dict or v.get("executed") is not False for v in scores.values())
        or any(
            v.get("model") != nine_wire.MODEL or v.get("mode") != "advice"
            for k, v in scores.items()
            if k != "pair"
        )
        or scores["room"].get("observed_at") != query["observed_at"]
        or any(scores["pair"].get(k) != query[k] for k in ("schema", "request_id", "observed_at"))
        or scores["pair"].get("binding") != native_power._binding(query)
        or scores["pair"].get("review", True) is not None
    ):
        raise ValueError("unbound_power_opinions")
    for name in names:
        _vote(lambda n, state, words: scores[n], name, expected[name][0], text)
    quoted = {}
    for name, words in parts.items():
        power = expected[name][0]
        quoted[words, name, power] = _vote(lambda n, state, raw: scores["excerpt:" + n], name, power, words)
    return {k: v for k, v in scores.items() if not k.startswith("excerpt:")}, quoted


def check_matrix(text, recordings):
    """Accept exactly one bound capture of each initial state, in any order."""
    checked = {}
    ids = set()
    for cell, query, scores in recordings:
        result = check_cell(text, cell, query, scores)
        if cell in checked or query["request_id"] in ids:
            raise ValueError("reused_power_recording")
        checked[cell] = result
        ids.add(query["request_id"])
    if set(checked) != set(range(4)):
        raise ValueError("incomplete_power_matrix")
    return checked
