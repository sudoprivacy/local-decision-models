"""Exercise the three independent decisions for a single synthetic employee turn.

The caller supplies trusted local inference functions, never hardware or a
remote-service fallback. The returned diagnostic is private test input.
"""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import UTC, datetime
from time import perf_counter_ns
from uuid import uuid4

import home_base_mixed_provider as provider

from ldm.mentor import native_power, nine_wire


def scene_catalog():
    scenes = [dict(id="after_work", name="下班离场", description="关闭灯光并将窗帘调整到离场位置")]
    revision = provider.service.sha(
        json.dumps([scenes, ["a" * 64]], sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    )
    return dict(scenes=scenes, revision=revision)


def _lamps(room):
    return {
        row["display_name"]: [
            row["state"][k] for k in ("power", "brightness_percent", "color_temperature_kelvin")
        ]
        for row in room["devices"]
    }


def _bound(query, answer):
    if (
        not isinstance(answer, dict)
        or answer.get("executed") is not False
        or answer.get("review", True) is not None
        or answer.get("binding") != native_power._binding(query)
        or any(answer.get(k) != query[k] for k in ("schema", "request_id", "observed_at"))
    ):
        raise ValueError("different_diagnostic_turn")


def _advice(vote):
    if (
        type(vote) is not dict
        or vote.get("model") != nine_wire.MODEL
        or vote.get("mode") != "advice"
        or vote.get("executed") is not False
        or type(vote.get("inference_ms")) is not int
        or vote["inference_ms"] < 0
    ):
        raise ValueError("invalid_initial_diagnostic")


def measure(text, *, paired, score, pair, ask, source, kit, catalog):
    """Collect the unmodified responses, including disagreements.

    Score the final planner even when the pair reviewer declines, to diagnose
    which model missed the request. Only the employee plugin may decide
    whether a plan is eligible. No manual entry, enrollment or field paths.
    """
    if type(paired) is not bool:
        raise ValueError("invalid_pairing")
    provider.service.packet(kit, catalog, text, **provider.FLAGS)
    scene = scene_catalog()
    timings = {}
    tape = {}

    def capture(raw):
        packet, result = ask(raw)
        tape.update(packet=packet, answer=result)
        return packet, result

    review = provider.reviewer(source=source, kit_pin=kit, catalog_pin=catalog, ask=capture)
    tag = dict(office_turn=uuid4().hex) if paired else {}
    started = perf_counter_ns()

    def timed(label, fn, *args):
        before = perf_counter_ns()
        result = fn(*args)
        timings[label] = (perf_counter_ns() - before) // 1_000_000
        return result

    vote = timed("scene", score, "scene.catalog", deepcopy(scene) | tag, text)
    _advice(vote)
    if (
        vote.get("action") != "delegate"
        or vote.get("revision") != scene["revision"]
        or vote.get("scene_id") is not None
    ):
        raise ValueError("scene_not_delegated")
    sample = nine_wire.synthetic_room(text)
    decision = timed("room", score, "room.lamp_goals", deepcopy(sample) | tag, text)
    _advice(decision)
    if decision.get("observed_at") != sample["observed_at"]:
        raise ValueError("different_initial_sample")
    query = dict(
        schema=native_power.SCHEMA,
        text=text,
        request_id=uuid4().hex,
        observed_at=sample["observed_at"],
        lamps=_lamps(sample),
        pair_only=True,
    )
    native_power._validate({k: v for k, v in query.items() if k != "pair_only"})
    # The deployed pair reviewer has an exact arity of two. For wider
    # requests still measure the full planner, without inventing a pair
    # vote or dropping a device. Never swallow faults for in-scope pairs.
    within_pair = sum(name in text for name in nine_wire.LAMPS) == 2
    opinion = None
    if within_pair:
        opinion = timed("pair", pair, deepcopy(query))
        _bound(query, opinion)
    fresh = nine_wire.synthetic_room(text)
    if _lamps(fresh) != query["lamps"] or datetime.fromisoformat(
        fresh["observed_at"]
    ) <= datetime.fromisoformat(sample["observed_at"]):
        raise ValueError("different_or_old_lamp_state")
    complete = dict(
        schema=native_power.SCHEMA,
        text=text,
        request_id=uuid4().hex,
        observed_at=fresh["observed_at"],
        lamps=_lamps(fresh),
        mixed_plan=dict(kit=kit, catalog=catalog, labels=dict(nine_wire.LAMPS)),
    )
    proposal = timed("plan", review, deepcopy(complete))
    _bound(complete, proposal)
    timings["total"] = (perf_counter_ns() - started) // 1_000_000
    return dict(
        schema="home.synthetic.mixed-assessment.v1" if within_pair else "home.synthetic.outside-pair.v1",
        created_at=datetime.now(UTC).isoformat(),
        paired=paired,
        words=text,
        catalog=scene,
        vote=vote,
        observed=sample,
        decision=decision,
        pair_request=query if within_pair else None,
        pair_reply=opinion,
        plan_request=complete,
        plan_reply=proposal,
        worker=tape,
        timings_ms=timings,
    )
