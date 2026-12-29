"""Replay frozen local power-head votes on a disposable four-state lamp fixture."""

from __future__ import annotations

import json
from collections import Counter

import home_base_final_effects as effects
from home_base_catalog_rehearsal import _exercise
from home_base_lamp_bridge import _catalog_goals, _check_envelope
from home_base_lamp_rehearsal import _place_plan, _rows
from home_base_pair_verdict import room_pair
from home_base_prepare import encoded, sha

from ldm.home_base_yeelight import from_snapshot


def check(record, trial, receipt):
    """Keep the offline local classification separate from a teacher or field reply."""
    required = {"room", "text", "snapshot", "registered_rooms"}
    if (
        type(record) is not dict
        or not required <= record.keys() <= required | {"registered_scenes"}
        or type(record.get("registered_scenes", [])) is not list
        or type(receipt) is not list
        or len(receipt) != 2
        or receipt[0] != sha(encoded(record))
        or type(receipt[1]) is not list
        or any(type(head) is not list for head in receipt[1])
    ):
        raise ValueError("invalid_local_ballot")
    room = from_snapshot(
        record["room"], record["snapshot"], registered_scenes=tuple(record.get("registered_scenes", ()))
    )
    text = record["text"]
    plan = _place_plan(record, trial)
    _check_envelope(room, text, plan)
    pair = room_pair(room, text)
    student = None
    if plan["route"] == "write":
        student = _catalog_goals(room, text, plan, set(pair), tuple(record["registered_rooms"]))
    scores = tuple(map(tuple, receipt[1]))
    code = effects.decide(scores)
    independent = None
    if code != effects.power.OTHER:
        independent = {
            name: {"op": op, "value": None} for name, op in zip(pair, effects.power.PAIRS[code], strict=True)
        }
    return room, text, plan, student, independent


def run_batch(inputs, proposals, scores):
    """Check every digest and every row before starting even the local mock."""
    streams = [_rows(*spec) for spec in (inputs, proposals, scores)]
    rows = [check(*parts) for parts in zip(*streams, strict=True)]
    if len({plan["request_binding"] for _, _, plan, _, _ in rows}) != len(rows):
        raise ValueError("duplicate_effects_replay")
    total = Counter()
    for row in rows:
        total.update(_exercise(*row))
    return dict(evidence="synthetic_local_effects", cases=len(rows), counts=dict(total))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "proposals", "scores"):
        parser.add_argument("--" + name, required=True, nargs=2, metavar=("PRIVATE_JSONL", "EXPECTED_SHA256"))
    print(json.dumps(run_batch(**vars(parser.parse_args())), sort_keys=True))
