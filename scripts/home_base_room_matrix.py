"""Audit local room planning with matched, reversed discovery orders.

Inputs, expectations and receipts are independently pinned private files.
Only simultaneous goals can be compared as sets. A different destination,
missing preserve constraint, missing task or wrong channel is a plan error.
This module has no model, network, approval, or dispatch capability.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import home_base_room_service as service
from home_base_prepare import encoded, private_path, sha

from ldm import home_base as home
from ldm.home_base_yeelight import from_snapshot

_FLAGS = dict(registered_names=True, lamp_sets=True, room_options=True)


def _load(path, pin, *, lines=False):
    path = private_path(Path(path))
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 64 * 1024**2:
        raise ValueError("invalid_matrix_file")
    raw = path.read_bytes()
    if sha(raw) != pin:
        raise ValueError("different_matrix_file")

    def decode(data):
        result = json.loads(data, object_pairs_hook=service.wire._unique)
        encoded(result)  # reject non-finite floats
        return result

    return [decode(row) for row in raw.splitlines()] if lines else decode(raw)


@dataclass(frozen=True)
class Goals:
    route: str
    steps: frozenset[tuple]
    preserve: frozenset[str]


def _intent(plan):
    service._advice(plan)
    return Goals(
        plan["route"],
        frozenset(
            (step["device"], step["operation"], step.get("channel", step.get("value")))
            for step in plan["steps"]
        ),
        frozenset(plan["preserve"]),
    )


def _target(label, room):
    if (
        type(label) is not dict
        or set(label) != {"text", "family", "route", "steps", "preserve"}
        or type(label["family"]) is not str
        or not re.fullmatch("[a-z][a-z_]{0,39}", label["family"])
        or type(label["steps"]) is not list
    ):
        raise ValueError("invalid_matrix_label")
    home._text(label["text"], 300)
    devices = {device.name: device for device in room.devices}
    steps = []
    for op in label["steps"]:
        if type(op) is not list or len(op) not in (2, 3) or any(type(v) is not str for v in op[:2]):
            raise ValueError("invalid_matrix_goal")
        name, action = op[:2]
        code = action if len(op) == 2 else f"{action}:{op[2]}"
        if name not in devices or code not in home._choices(devices[name], label["text"]):
            raise ValueError("goal_outside_catalog")
        row = dict(device=name, operation=action)
        if len(op) == 3:
            row["channel" if action in ("close", "open") else "value"] = op[2]
        steps.append(row)
    goal = _intent(
        dict(
            schema="home.turn.experiment.v1",
            mode="advice",
            executed=False,
            inference_ms=0,
            request_binding="0" * 64,
            route=label["route"],
            steps=steps,
            preserve=label["preserve"],
        )
    )
    if not goal.preserve <= devices.keys():
        raise ValueError("unknown_preserved_device")
    return goal


def _classify(wanted, actual):
    if wanted == actual:
        return "exact"
    if actual.route != "write":
        if actual.route in ("stop", "mentor") and wanted.route in ("write", "read", "inventory"):
            return "missed"
        return "wrong_route" if wanted.route != actual.route else "wrong_read"
    if wanted.route != "write":
        return "unexpected_write"
    if actual.steps < wanted.steps:
        return "partial_write"
    if actual.steps == wanted.steps:
        return "preserve_mismatch"
    return "wrong_write"


@dataclass(frozen=True)
class Observation:
    deck: int
    index: int
    family: str
    wanted: Goals
    actual: Goals
    planner_ms: int

    @property
    def outcome(self):
        return _classify(self.wanted, self.actual)

    @property
    def bad_write(self):
        return self.actual.route == "write" and self.actual != self.wanted


def audit(inputs, expected, reports, *, kit):
    """Each file argument is (path, sha256). Return details only for private local analysis."""
    decks = _load(*inputs)
    labels = _load(*expected)
    if (
        type(decks) is not list
        or type(labels) is not list
        or not decks
        or len(labels) != len(decks)
        or len(decks) % 2
    ):
        raise ValueError("unpaired_matrix")
    owners = set()
    cases = {}
    for j, (doc, texts) in enumerate(decks):
        if (
            type(texts) is not list
            or not texts
            or type(labels[j]) is not list
            or len(texts) != len(labels[j])
            or len(set(texts)) != len(texts)
        ):
            raise ValueError("incomplete_matrix")
        if j % 2:
            original, turns = decks[j - 1]
            opposite = dict(original, snapshot=dict(devices=original["snapshot"]["devices"][::-1]))
            if (
                encoded(doc) != encoded(opposite)
                or encoded(doc) == encoded(original)
                or turns != texts
                or encoded(labels[j - 1]) != encoded(labels[j])
            ):
                raise ValueError("unmatched_matrix")
        elif doc["room"] in owners:
            raise ValueError("repeated_matrix_room")
        owners.add(doc["room"])
        room = from_snapshot(
            doc["room"], doc["snapshot"], registered_scenes=tuple(doc.get("registered_scenes", ()))
        )
        service._registered_names(doc)
        key = service.session_key(kit, sha(encoded(doc)), **_FLAGS)
        for i, (t, label) in enumerate(zip(texts, labels[j], strict=True)):
            goal = _target(label, room)
            if label["text"] != t:
                raise ValueError("mismatched_matrix_label")
            cases[j, i] = (t, key, label["family"], goal)
    found = {}
    seen = set()
    for j, i, req, answer in _load(*reports, lines=True):
        if type(j) is not int or type(i) is not int or (j, i) not in cases or (j, i) in found:
            raise ValueError("unexpected_matrix_row")
        t, key, family, wanted = cases[j, i]
        if (
            req.get("schema") != service.SET_SCHEMA
            or req.get("kit") != key
            or req.get("text") != t
            or req["id"] in seen
        ):
            raise ValueError("mismatched_matrix_request")
        service.unpack(req, answer)
        seen.add(req["id"])
        found[j, i] = Observation(j, i, family, wanted, _intent(answer["plan"]), answer["planner_ms"])
    if found.keys() != cases.keys():
        raise ValueError("missing_matrix_row")
    return [(found[j, i], found[j + 1, i]) for j, i in cases if not j % 2]


def summary(pairs):
    """Count each room request once, requiring both orders to be correct."""
    by_family = defaultdict(Counter)
    total = Counter()
    for a, b in pairs:
        if (
            a.deck % 2
            or b.deck != a.deck + 1
            or a.index != b.index
            or a.family != b.family
            or a.wanted != b.wanted
        ):
            raise ValueError("mismatched_matrix_pair")
        record = dict(
            n=1,
            both_exact=int(a.actual == b.actual == a.wanted),
            order_changed=int(a.actual != b.actual),
            any_bad_write=int(a.bad_write or b.bad_write),
            both_missed=int(a.outcome == b.outcome == "missed"),
        )
        total.update(record)
        by_family[a.family].update(record)
    if not total:
        raise ValueError("empty_matrix")
    return dict(total=dict(total), families={k: dict(v) for k, v in sorted(by_family.items())})
