"""Compare paired, offline room-context and location-preview receipts.

Callers pin both input and output digests before loading the private rows.
No answer or reference suggestion is passed to either inference job.
"""

from __future__ import annotations

import math
from collections import Counter

import home_base_place_preview as preview
import home_base_room_context as context
from home_base_mixed_intent import _statistics
from home_base_prepare import encoded, sha

from ldm.home_base import Decision


def _parse(choice):
    if type(choice) is not list or len(choice) != 3:
        raise ValueError("invalid_location_choice")
    route, steps, keep = choice
    if (
        route not in ("write", "read", "inventory", "stop", "mentor")
        or type(steps) is not list
        or type(keep) is not list
        or (route in ("read", "write")) != bool(steps)
        or (route != "write" and keep)
        or any(type(name) is not str or not name for name in keep)
        or any(
            type(item) is not dict
            or type(item.get("device")) is not str
            or type(item.get("operation")) is not str
            or any(type(item[k]) is not int for k in ("channel", "value") if k in item)
            for item in steps
        )
    ):
        raise ValueError("invalid_location_choice")
    decision = context.channel.review._decision(
        dict(mode="advice", executed=False, route=route, steps=steps, preserve=keep)
    )
    # These are unordered final states, never a timeline. Retain multiplicities.
    return Decision(route, tuple(sorted(decision.steps)), tuple(sorted(keep)))


def audit(rows, heads):
    """Recheck every location decision. A withheld draft must be an empty stop."""
    counts = Counter()
    seen = set()
    for row, expected, reference, receipt in rows:
        room = context.channel._input(row)
        text = row["text"]
        key = sha(encoded(row))
        if key in seen:
            raise ValueError("duplicate_location_case")
        seen.add(key)
        if (
            reference["trial"] != context.VERSION
            or reference["neutral"] is not False
            or reference["changed"] is not False
            or reference["record"] != key
            or reference["model_input"]
            != sha(encoded(context._inputs(context.questions(row, neutral=False))))
            or receipt["trial"] != preview.VERSION
            or receipt["record"] != key
        ):
            raise ValueError("unpaired_location_case")
        plan = receipt["plan"]
        if (
            plan["schema"] != context.channel.turn.VERSION
            or plan["request_binding"] != context.channel.turn.binding(room, text)
            or plan["executed"] is not False
            or plan["mode"] != "advice"
        ):
            raise ValueError("wrong_location_plan")
        source = reference["choice"]
        before = _parse(source)
        check = before.route in ("read", "write", "inventory")
        held = False
        if check:
            marks = preview.ballot(heads, preview.place.encode(room, text))
            held = not preview.place.in_scope(room, text, marks, [k for k, _ in before.steps])
        actual = [plan["route"], plan["steps"], plan["preserve"]]
        elapsed = receipt["location_ms"]
        if (
            receipt["location_checked"] is not check
            or receipt["location_withheld"] is not held
            or type(elapsed) not in (float, int)
            or not math.isfinite(elapsed)
            or elapsed < 0
            or (elapsed > 0) != check
            or encoded(actual) != encoded(["stop", [], []] if held else source)
        ):
            raise ValueError("unexpected_location_revision")
        after = _parse(actual)
        answer = _parse(expected)
        _statistics(counts, answer, before, after)
        counts["checked"] += check
        counts["withheld"] += held
        if after.route == "write" and answer != after:
            if answer.route == "write" and answer.steps == after.steps:
                counts["preserve_only_mismatch"] += 1
            else:
                counts["action_mismatch"] += 1
    if not seen:
        raise ValueError("empty_location_comparison")
    return dict(counts)
