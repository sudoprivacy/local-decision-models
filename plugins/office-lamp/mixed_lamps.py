"""Opt-in brightness with another lamp's power or explicit preservation.

No grant is inferred from a model. All paths use existing signed field clients.
The extra local profile only narrows the previously enrolled employee scope.
"""

import hashlib
import json
import os
import re
import uuid
from contextlib import closing
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from . import native_review as native
from . import room_batch as batch
from .lamp_score_receipt import brightness_mentions, property_action

FILE = "office-mixed-lamps.json"
SCHEMA = "office.mixed-lamps.v1"
PLANNER = "home.room.mixed.v1"
GUARDED_SCHEMA = "office.mixed-lamps.v2"
GUARDED_PLANNER = "home.room.mixed.v2"
LIGHTING_PLANNER = "home.room.mixed.v3"
WHOLE_SCHEMA = "office.mixed-lamps.v3"
WITH_PRESERVE = (GUARDED_SCHEMA, WHOLE_SCHEMA)


def digest(data):
    return hashlib.sha256(native.encode(data)).hexdigest()


def compatible_primary(result, snapshot, text, goals, *, schema=SCHEMA):
    """A partial device vote may only constrain the two complete, independent plans.

    Never lift a read, hold, relative command, confirmation or conflicting choice.
    The scene vote has already been checked against this turn's catalog.
    """
    base = {"mode", "model", "executed", "target", "action", "observed_at", "inference_ms"}
    if not base <= set(result) or type(result["inference_ms"]) is not int or result["inference_ms"] < 0:
        return False
    extras = set(result) - base
    if "scene_routing_ms" in result:
        elapsed = result["scene_routing_ms"]
        if type(elapsed) is not int or not 0 <= elapsed <= result["inference_ms"]:
            return False
        extras.remove("scene_routing_ms")
    if {"room_model_format", "compound_kelvin_supported"} <= extras:
        if (
            result["room_model_format"] not in ("lamp_goals", "scenes/lamp_goals")
            or result["compound_kelvin_supported"] is not True
        ):
            return False
        extras.difference_update(("room_model_format", "compound_kelvin_supported"))
    if result["action"] == "clarify":
        if extras:
            return False
        if result["target"] in ("clarify", None):
            return True
        # In the explicitly enrolled whole-plan mode the old one-target
        # classifier may identify a member without deciding on an action.
        # This only permits asking for the unhinted room plan. Neither a
        # direction nor a missing member may be inferred from this vote.
        if (schema != WHOLE_SCHEMA or result.get("room_model_format") != "lamp_goals"
                or "scene_routing_ms" not in result or len(goals) != 2):
            return False
        matches = [d for d in snapshot["devices"] if d["label"] == result["target"]]
        if len(matches) != 1 or matches[0]["product_type"] != 3 or matches[0].get("online") is not True:
            return False
        name = matches[0].get("display_name")
        return name in goals and name in text and goals[name][0] in ("bright", "on", "off")
    if result.get("room_model_format") != "lamp_goals" or "scene_routing_ms" not in result:
        return False
    rows = [d for d in snapshot["devices"] if d["label"] == result["target"] and d["product_type"] == 3]
    if len(rows) != 1 or rows[0]["online"] is not True or rows[0].get("display_name") not in goals:
        return False
    row = rows[0]
    op, value = goals[row["display_name"]]
    if op in ("on", "off"):
        return not extras and result["action"] == "turn_" + op
    # The primary must have selected exactly the same absolute level on the
    # same lamp, from this precise observation, with no hidden third effect.
    if op != "bright" or extras != {"room_brightness"} or row["state"]["power"] is not True:
        return False
    mentions = brightness_mentions(text)
    if len(mentions) != 1 or type(value) is not int or mentions[0]["value"] != value:
        return False
    before = row["state"]["brightness_percent"]
    if before == value or result["action"] != property_action("brightness_percent", before, value):
        return False
    expected = dict(mode="set", amount=value, before=before, goal=value, literal=mentions[0]["literal"])
    return native.encode(result["room_brightness"]) == native.encode(expected)


def profile_for(daily):
    binding = Path(
        os.environ.get("MOSSWORK_LAMP_BINDING", str(Path.home() / ".mosswork/office-lamp-binding.json"))
    )
    path = binding.with_name(FILE)
    if path.is_symlink():
        raise ValueError("invalid mixed profile")
    try:
        with path.open("rb") as stream:
            raw = stream.read(8193)
    except FileNotFoundError:
        return None
    if len(raw) > 8192:
        raise ValueError("oversized mixed profile")
    cfg = json.loads(raw, object_pairs_hook=native.unique)
    if (
        type(cfg) is not dict
        or set(cfg) != {"schema", "daily", "mode", "kit", "catalog", "pairs"}
        or cfg["schema"] not in (SCHEMA, *WITH_PRESERVE)
        or cfg["daily"] != digest(daily)
        or cfg["mode"] not in ("preview", "review")
        or not all(
            isinstance(cfg[k], str) and re.fullmatch("[0-9a-f]{64}", cfg[k]) for k in ("kit", "catalog")
        )
        or type(cfg["pairs"]) is not list
        or not 1 <= len(cfg["pairs"]) <= (24 if cfg["schema"] in WITH_PRESERVE else 12)
    ):
        raise ValueError("invalid mixed profile")
    seen = set()
    for rule in cfg["pairs"]:
        role = "preserve" if cfg["schema"] in WITH_PRESERVE and type(rule) is dict and "preserve" in rule else "power"
        if (
            type(rule) is not dict
            or set(rule) != {"brightness", role, "values"}
            or rule["brightness"] not in daily["targets"]
            or rule[role] not in daily["targets"]
            or rule["brightness"] == rule[role]
            or type(rule["values"]) is not list
            or not 1 <= len(rule["values"]) <= 100
            or not all(type(n) is int and 1 <= n <= 100 for n in rule["values"])
            or len(set(rule["values"])) != len(rule["values"])
        ):
            raise ValueError("invalid mixed target")
        seen.add((rule["brightness"], role, rule[role]))
    if len(seen) != len(cfg["pairs"]):
        raise ValueError("duplicate targets")
    return cfg


def room_plan(model, context, policy, text, sample, cfg, expected, preserve):
    """Neither the independent pair opinion nor approved targets go to the planner."""
    query = dict(
        schema=native.SCHEMA,
        text=text,
        request_id=uuid.uuid4().hex,
        observed_at=sample["observed_at"],
        lamps=native.lamps(sample),
        mixed_plan=dict(
            kit=cfg["kit"],
            catalog=cfg["catalog"],
            labels={
                row["display_name"]: row["label"] for row in sample["devices"] if row["product_type"] == 3
            },
        ),
    )
    lighting = cfg["schema"] == native.PAIR_PLANNED_SCHEMA
    guarded = lighting or cfg["schema"] in WITH_PRESERVE
    contract = LIGHTING_PLANNER if lighting else GUARDED_PLANNER
    if guarded:
        # The same protocol for both operations. Do not hint at which one is expected.
        query["mixed_plan"]["contract"] = contract
    elif preserve:
        raise ValueError("preservation requires explicit enrollment")
    answer = native.post(model, context, policy, native.encode(query))
    if (
        type(answer) is not dict
        or set(answer)
        != {"schema", "request_id", "observed_at", "binding", "executed", "review", "evidence", "elapsed_ms"}
        or any(query[k] != answer[k] for k in ("schema", "request_id", "observed_at"))
        or answer["binding"] != digest(query)
        or answer["executed"] is not False
        or answer["review"] is not None
        or type(answer["elapsed_ms"]) is not int
        or not 0 <= answer["elapsed_ms"] <= 5000
    ):
        raise ValueError("unbound room plan")
    proof = answer["evidence"]
    keys = {"source", "steps", "request_binding", "inference_ms"}
    if guarded:
        keys.add("preserve")
    if (
        type(proof) is not dict
        or set(proof) != keys
        or proof["source"] != (contract if guarded else PLANNER)
        or (guarded and proof["preserve"] != preserve)
        or not isinstance(proof["request_binding"], str)
        or not re.fullmatch("[0-9a-f]{64}", proof["request_binding"])
        or type(proof["inference_ms"]) not in (int, float)
        or not 0 <= proof["inference_ms"] <= 5000
        or type(proof["steps"]) is not list
        or len(proof["steps"]) != len(expected)
        or len(expected) + len(preserve) != 2
        or {native.encode(s) for s in expected} != {native.encode(s) for s in proof["steps"]}
    ):
        raise ValueError("incomplete mixed plan")
    return proof


def _claim(db, policy, message, plan, sample):
    scope = policy["actor"], policy["thread"]
    observed = native.current(sample).astimezone(timezone.utc).isoformat(timespec="microseconds")
    with db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "CREATE TABLE IF NOT EXISTS mixed_lamp_turns (actor TEXT, thread TEXT, message TEXT, "
            "plan TEXT, observed TEXT, state TEXT, metadata TEXT, PRIMARY KEY(actor,thread,message))"
        )
        row = db.execute(
            "SELECT state FROM mixed_lamp_turns WHERE actor=? AND thread=? AND message=?", (*scope, message)
        ).fetchone()
        if row:
            return "duplicate"
        db.execute("CREATE INDEX IF NOT EXISTS mixed_recent ON mixed_lamp_turns(actor,thread,observed)")
        db.execute(
            "CREATE INDEX IF NOT EXISTS mixed_pending ON mixed_lamp_turns(actor,thread) WHERE state!='verified'"
        )
        if (
            db.execute(
                "SELECT 1 FROM mixed_lamp_turns WHERE actor=? AND thread=? AND state!='verified' LIMIT 1",
                scope,
            ).fetchone()
            or db.execute(
                "SELECT 1 FROM mixed_lamp_turns WHERE actor=? AND thread=? AND observed>=? LIMIT 1",
                (*scope, observed),
            ).fetchone()
        ):
            return "unresolved"
        db.execute(
            "INSERT INTO mixed_lamp_turns VALUES (?,?,?,?,?,?,?)",
            (*scope, message, json.dumps(plan, ensure_ascii=False), observed, "pending", "[]"),
        )
    return "accepted"


def _save(db, policy, message, sample, members, state):
    with db:
        n = db.execute(
            "UPDATE mixed_lamp_turns SET state=?,observed=?,metadata=? "
            "WHERE actor=? AND thread=? AND message=? AND state='pending'",
            (
                state,
                native.current(sample).astimezone(timezone.utc).isoformat(timespec="microseconds"),
                json.dumps(members, ensure_ascii=False),
                policy["actor"],
                policy["thread"],
                message,
            ),
        ).rowcount
        if n != 1:
            raise ValueError("lost mixed claim")


def _emit(host, request, policy, history, message, text, sample, row, field, target, identity, cost, timings):
    old = row["state"][field]
    evidence = dict(
        model="home-decision-9b",
        mode="advice",
        executed=False,
        inference_ms=cost,
        target=row["label"],
        observed_at=sample["observed_at"],
    )
    receipt = {}
    if field == "brightness_percent":
        (literal,) = brightness_mentions(text)
        if literal["value"] != target:
            raise ValueError("different literal")
        evidence.update(
            action=property_action(field, old, target),
            room_brightness=dict(
                mode="set", amount=target, before=old, goal=target, literal=literal["literal"]
            ),
        )
        host.request_property(policy, message, text, sample["devices"], row, evidence, receipt_out=receipt)
        expected = dict(
            status="property_observed",
            label=row["label"],
            property=field,
            requested_value=target,
            property_before=old,
            property_after=target,
            other_properties_unchanged=True,
        )
    else:
        evidence.update(action="turn_on" if target else "turn_off")
        host.room_power_turn(
            request,
            policy,
            message,
            text,
            history,
            sample,
            row,
            evidence,
            target,
            timings,
            receipt_out=receipt,
            reviewed_identity=identity,
        )
        expected = dict(
            status="power_observed", lamp_name=row["display_name"], requested_power=target, power_after=target
        )
        handle = sample["lamp_bindings"][row["display_name"]].get("target_handle")
        if receipt.get("target_handle") != handle:
            raise ValueError("different power target")
    expected.update(message=message, gateway_ack=True, executed=True, model_action=evidence["action"])
    if receipt.get("environment") not in ("office", "fixture") or any(
        type(receipt.get(k)) is not type(v) or receipt[k] != v for k, v in expected.items()
    ):
        raise ValueError("missing receipt")
    return receipt["environment"]


def run(host, request, context, policy, message, text, history, initial, goals, daily, cfg, timings):
    """Pairs here are simultaneous. Do the level first so a refused value cannot toggle the other lamp."""
    completed, sent, claimed = [], False, False
    try:
        (level,) = (name for name, (op, _) in goals.items() if op == "bright")
        (other,) = (name for name, (op, _) in goals.items() if op in ("on", "off", "preserve"))
        value = goals[level][1]
        role = "preserve" if goals[other][0] == "preserve" else "power"
        preserve = [other] if role == "preserve" else []
        if len(goals) != 2 or (preserve and cfg["schema"] not in WITH_PRESERVE):
            raise ValueError("unsupported pairing")
        (rule,) = (r for r in cfg["pairs"] if r["brightness"] == level and r.get(role) == other)
        (literal,) = brightness_mentions(text)
        if (
            type(value) is not int
            or value not in rule["values"]
            or literal["value"] != value
            or not isinstance(message, str)
            or not message
            or message.startswith("cron:")
        ):
            raise ValueError("unregistered goal")
        desired = [(level, "brightness_percent", value)]
        steps = [dict(device=level, operation="brightness", value=value)]
        if preserve:
            baseline = native.lamps(initial)[other]
            description = "保持不变"
        else:
            power = goals[other][0] == "on"
            desired.append((other, "power", power))
            steps.append(dict(device=other, operation=goals[other][0]))
            description = "打开" if power else "关闭"
        control = getattr(getattr(request, "runtime", None), "control", None)

        def check(sample):
            if (
                getattr(control, "drain_requested", False)
                or host._load_binding() != policy
                or not host.registered_model(request, policy)
                or not host._baseline_enabled(policy)
                or not host._baseline_enabled(policy, group=True)
                or policy.get("legacy_field_transport")
                or not policy.get("web_score_key_file")
                or not policy.get("property_web_score_key_file")
                or not policy.get("property_policy_sha256")
                or not all(
                    policy.get(k) is True
                    for k in (
                        "room_named_lamp_control",
                        "room_lamp_control",
                        "property_control",
                        "room_property_receipts",
                        "room_batch_control",
                    )
                )
                or native.active_profile(policy, daily=True) != daily
                or profile_for(daily) != cfg
                or not 0 <= (datetime.now(timezone.utc) - native.current(sample)).total_seconds() <= 5
            ):
                raise ValueError("mixed scope changed")
            states = native.lamps(sample)
            if set(states) != set(daily["targets"]) or not states[level][0]:
                raise ValueError("level unavailable")
            rows = {r["display_name"]: r for r in sample["devices"] if r["product_type"] == 3}
            if len({r["label"] for r in rows.values()}) != 4:
                raise ValueError("duplicate labels")
            for name, row in rows.items():
                identity, named = host.absolute_binding(policy, sample, row)
                if identity != daily["targets"][name]["identity"] or named["power"] is not states[name][0]:
                    raise ValueError("lamp binding changed")
            if preserve:
                if states[other] != baseline:
                    raise ValueError("protected lamp changed")
            else:
                native.check_scope(daily, other, power, daily["targets"][other]["identity"])
            return rows

        def fresh(previous):
            sample = host.read_status(policy, room=True, room_properties=True)
            check(sample)
            if not native.stable(previous, sample):
                raise ValueError("different room state")
            return sample

        if not native.lamps(initial)[level][0]:
            return f"{level}当前关闭，调亮度前需要先打开。两盏灯都没有操作。"
        # The first opinion can take several seconds. Never pin it to a new
        # sample unless the stable hardware identities and states agree.
        before = fresh(initial)
        proof = room_plan(request.model, context, policy, text, before, cfg, steps, preserve)
        check(before)
        timings["mixed_plan_ms"] = round(proof["inference_ms"])
        sample = fresh(before)
        rows = check(sample)
        plan = [(n, k, v) for n, k, v in desired if rows[n]["state"][k] != v]
        summary = f"{level}亮度 {value}%，{other}{description}"
        if cfg["mode"] == "preview" or daily["mode"] != "review":
            return f"组合预览通过，{summary}。没有发送设备指令。"
        root = digest([policy["actor"], policy["thread"], message])[:32]
        with closing(batch.database()) as db:
            record = dict(steps=steps, preserve=preserve, baseline=baseline) if preserve else steps
            claim = _claim(db, policy, message, record, sample)
            if claim == "duplicate":
                return "这条组合请求已受理，请查看原回执。没有重复发送。"
            if claim != "accepted":
                return "上一次组合操作尚未核清，请核对现场状态。没有发送新指令。"
            claimed = True
            environment = None
            for i, (name, field, target) in enumerate(plan):
                rows = check(sample)
                row = rows[name]
                child = batch.child_id(root, i)
                sent = True
                current = _emit(
                    host,
                    request,
                    policy,
                    history,
                    child,
                    text,
                    sample,
                    row,
                    field,
                    target,
                    daily["targets"][name]["identity"],
                    round(proof["inference_ms"]),
                    timings,
                )
                if environment is not None and current != environment:
                    raise ValueError("mixed environments")
                environment = current
                expected = deepcopy(sample)
                next(d for d in expected["devices"] if d["label"] == row["label"])["state"][field] = target
                sample = fresh(expected)
                completed.append(
                    dict(name=name, field=field, value=target, message=child, environment=current)
                )
                _save(db, policy, message, sample, completed, "pending")
            current_rows = check(sample)
            if any(current_rows[n]["state"][k] != v for n, k, v in desired):
                raise ValueError("goals not met")
            _save(db, policy, message, sample, completed, "verified")
        if not plan:
            return f"{summary}。两项已经到位，复读一致，未发送设备指令。"
        where = "模拟网关" if environment == "fixture" else "办公室网关"
        return f"{summary}。{where}确认 {len(completed)} 项变化，已读回两项目标，其他可控设备状态未变。"
    except Exception:
        if sent or claimed:
            confirmed = "、".join(m["name"] for m in completed)
            prefix = f"{confirmed}已确认并读回。" if confirmed else ""
            return prefix + "组合操作尚未全部核实。请核对灯态和本次回执，没有自动重发。"
        return "无法同时核实两盏灯的完整目标和登记，本次没有发送指令。"
