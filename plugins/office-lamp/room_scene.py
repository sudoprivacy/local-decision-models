"""Run a reviewed site recipe using genuine member votes and the existing field clients."""

import http.client
import json
import sqlite3
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from datetime import datetime, timedelta
from itertools import groupby
from time import perf_counter_ns, sleep
from typing import NamedTuple
from unicodedata import normalize

from openai import APIError

from . import office_scene_plan as planner
from . import room_batch


def describe(plan):
    counts = {}
    for m in plan["members"]:
        key = m["property"], m["goal"]
        counts[key] = counts.get(key, 0) + 1
    parts = []
    for (prop, goal), n in counts.items():
        if prop == "power":
            parts.append(f"{'打开' if goal else '关闭'} {n} 盏灯")
        elif prop == "channel_power":
            parts.append(f"{'闭合' if goal else '断开'} {n} 路触点")
        else:
            parts.append(f"{n} 幅窗帘调到 {goal}%")
    return "、".join(parts)


def explain_registered_scene(policy, catalog, snapshot, text):
    """Render a model-selected help response. Never select or submit an action."""
    if not catalog:
        return None
    question = normalize("NFKC", text).casefold()
    mentions = [item for item in catalog["scenes"]
                if normalize("NFKC", item["name"]).casefold() in question]
    if not mentions:
        return None
    if len(mentions) > 1:
        return "匹配到多个场景。请说明想了解哪一个。"
    entry, = mentions
    try:
        plan = planner.registered_plan(policy, entry["id"], snapshot)
    except (KeyError, OSError, TypeError, ValueError):
        return f"暂时无法核对「{entry['name']}」的场景设置。本次没有操作设备。"
    return f"「{entry['name']}」会{describe(plan)}。本次只查看了设置，没有操作设备。"


class SceneSelection(NamedTuple):
    # Keep the local registration ordinal out of both the prompt and the saved offer.
    frame: dict
    power_ordinal: int | None


def offer_and_frame(policy, snapshot, result):
    directory = planner.catalog(policy)
    meta, = (s for s in directory["scenes"] if s["id"] == result["scene_id"])
    if result["revision"] != directory["revision"] or result["action"] != "run_scene" or result["target"] != "scene":
        raise ValueError("Scene selection differs from the active catalog")
    plan = planner.registered_plan(policy, meta["id"], snapshot)
    proposal = {"scene_id": meta["id"], "name": meta["name"], "description": meta["description"],
                "catalog_revision": directory["revision"], "plan_revision": plan["revision"],
                "display": describe(plan), "targets": len(plan["members"])}
    frame = planner.step_frame(meta, plan["revision"], plan, snapshot["observed_at"])
    ordinal = None
    if len(frame["steps"]) == 1 and frame["steps"][0]["property"] == "power":
        # Child IDs use the full registration order, even when earlier members are at goal.
        ordinal, = (i for i, member in enumerate(plan["members"]) if member["goal"] != plan["observations"][i])
    return proposal, SceneSelection(frame, ordinal)


def other_properties(snapshot, members):
    ignore = {}
    for m in members:
        ignore.setdefault(m["label"], set()).add((m["property"], m["channel"]))
        if m["property"] == "position_percent":
            ignore[m["label"]].add(("target_position_percent", None))
    result = {}
    for row in snapshot["devices"]:
        if row["product_type"] not in (3, 6, 7, 13):
            continue
        excluded = ignore.get(row["label"], set())
        values = {"online": row["online"]}
        for key, value in row["state"].items():
            if key == "channel_power":
                values[key] = {n: v for n, v in value.items() if (key, int(n)) not in excluded}
            elif (key, None) not in excluded:
                values[key] = value
        result[row["label"]] = values
    return result


def independent_waves(members, changed):
    """Schedule the longest node queues first, retaining channel order within a node."""
    queues = defaultdict(deque)
    ordered = []
    nodes = set()
    for i in changed:
        row = members[i]
        node = row["room_id"], row["node_id"]
        queues[node].append(i)
        if not ordered or node in nodes or len(nodes) == 3:
            ordered.append([])
            nodes.clear()
        ordered[-1].append(i)
        nodes.add(node)
    # Retain the previous order whenever reordering cannot save a wait.
    minimum = max((len(changed) + 2) // 3, max(map(len, queues.values()), default=0))
    if len(ordered) == minimum:
        yield from ordered
        return
    while queues:
        # One readback covers every sibling on its own node. Never send siblings
        # together, even for a scene with explicit independent-node approval.
        picked = sorted(queues, key=lambda node: (-len(queues[node]), queues[node][0]))[:3]
        yield sorted(queues[node].popleft() for node in picked)
        for node in picked:
            if not queues[node]:
                del queues[node]


def execution_units(plan, group_lamps, member_goals=False):
    """Each unit finishes before the next. A contact node owns all of its sibling readbacks."""
    step_for_index = {i: start for start, stop in plan.get("named_lamp_steps", ()) for i in range(start, stop)}

    def group_key(i):
        member = plan["members"][i]
        if member["property"] == "channel_power" and plan.get("independent_contacts"):
            return ("contacts", member["goal"])
        if group_lamps and member["property"] == "power":
            step = step_for_index.get(i)
            return ("power", (step, None if member_goals and step is not None else member["goal"]))
        return ("single", i)

    for (kind, _), indices in groupby(range(len(plan["members"])), key=group_key):
        changed = [i for i in indices if plan["members"][i]["goal"] != plan["observations"][i]]
        if kind == "contacts":
            yield from independent_waves(plan["members"], changed)
            continue
        # The signed field contract accepts at most thirteen members per packet.
        for offset in range(0, len(changed), 13):
            yield changed[offset:offset + 13]


def confirmed_member(child, member, receipt):
    status, after = {"power": ("power_observed", "power_after"),
                     "position_percent": ("position_observed", "position_after"),
                     "channel_power": ("contact_observed", "contact_after")}[member["property"]]
    return (isinstance(receipt, dict) and receipt.get("message") == child and receipt.get("status") == status
            and type(receipt.get(after)) is type(member["goal"]) and receipt[after] == member["goal"]
            and receipt.get("gateway_ack") is True and receipt.get("executed") is True)


def contact_receipts(write, snapshot, jobs):
    """Yield receipts as they arrive so a crash cannot erase another node's verified result."""
    with ThreadPoolExecutor(max_workers=len(jobs)) as workers:
        pending = {workers.submit(write, child, snapshot, member, vote): index
                   for index, (child, member, vote) in enumerate(jobs)}
        for future in as_completed(pending):
            try:
                receipt = future.result()
            except Exception:
                # A failed field call can have reached its node. Reconcile without retrying.
                receipt = None
            yield pending[future], receipt


def run(policy, message, approved, *, raw, read, fresh, score, write, write_lamps=None, selection=None,
        prepare_identity=None, write_single_power=None, early_score=None, power_probe=None):
    """Read and score the complete change set before the first field submission."""
    started = perf_counter_ns()
    report = {"targets": approved["targets"], "verified_writes": 0, "at_goal": None, "complete": False}
    with closing(room_batch.database()) as db:
        extra = {"probe": power_probe} if type(power_probe) is room_batch.SceneProbe and prepare_identity else {}
        code = room_batch.start_confirmed(db, policy, message, {"scene": approved}, **extra)
        if code is None:
            return previous(db, policy, message, approved) or {**report, "status": "already_claimed"}
        errors = (KeyError, TypeError, ValueError, OSError, sqlite3.Error, http.client.HTTPException, APIError)
        submitted = False
        journal = {"scene": approved}
        last_sample = None
        received_ns = None
        earliest_after_dispatch = None

        durations = {}
        def timed(phase, call, *args):
            begin = perf_counter_ns()
            try:
                return call(*args)
            finally:
                durations[phase] = durations.get(phase, 0) + perf_counter_ns() - begin

        def observe(phase):
            nonlocal last_sample, received_ns
            for attempt_number in range(2):
                server_ms = {}
                begin = perf_counter_ns()
                try:
                    sample = read(server_ms)
                finally:
                    received = perf_counter_ns()
                    elapsed = received - begin
                    durations[phase] = durations.get(phase, 0) + elapsed
                    attempt = {"phase": phase, "elapsed_ms": round(elapsed / 1_000_000, 3)}
                    if server_ms:
                        attempt["server_ms"] = server_ms
                    report.setdefault("room_reads", []).append(attempt)
                if not isinstance(sample, dict) or not fresh(sample):
                    raise ValueError("Missing fresh room observation")
                stamp = datetime.fromisoformat(sample["observed_at"])
                if last_sample is None or (stamp >= last_sample and not submitted):
                    break
                if submitted and stamp > last_sample and stamp >= earliest_after_dispatch:
                    break
                if attempt_number == 0:
                    # Two immediate reads can land on the same Windows clock tick.
                    # Wait before the one existing retry. Never replay the field action
                    # or accept a sample that predates dispatch.
                    sleep(0.020)
            else:
                report["observation_order_failed"] = True
                raise ValueError("Room observation predates the scene step")
            plan = planner.registered_plan(policy, approved["scene_id"], sample)
            if plan["revision"] != approved["plan_revision"] or len(plan["members"]) != approved["targets"]:
                raise ValueError("Physical membership changed after review")
            last_sample, received_ns = stamp, received
            return sample, plan

        def readback(baseline):
            sample, observed = observe("final_room_read")
            report["at_goal"] = sum(member["goal"] == value for member, value in
                                    zip(observed["members"], observed["observations"], strict=True))
            report["other_properties_unchanged"] = other_properties(sample, observed["members"]) == baseline
            report["final_observed_at"] = sample["observed_at"]

        try:
            directory = planner.catalog(policy)
            meta, = (s for s in directory["scenes"] if s["id"] == approved["scene_id"])
            if directory["revision"] != approved["catalog_revision"]:
                raise ValueError("Scene changed after review")
            selection_frame = selection.frame if selection is not None else None
            overlap = bool(selection_frame and selection_frame["steps"] and fresh(selection_frame))
            if overlap:
                # The field read is independent of the model. Keep the model on the
                # calling thread and join the read before validating or dispatching.
                last_sample = datetime.fromisoformat(selection_frame["observed_at"])
                # Only suppress the ordinary hint if the committed child matches.
                # The field independently checks identity and expires its own probe.
                if (prepare_identity and selection.power_ordinal is not None
                        and selection_frame["revision"] == approved["plan_revision"]):
                    child = room_batch.child_id(code, selection.power_ordinal)
                    if not extra or child != power_probe.child:
                        prepare_identity(child)
                with ThreadPoolExecutor(max_workers=1) as worker:
                    pending_read = worker.submit(observe, "initial_room_read")
                    if early_score is None:
                        earlier_advice = timed("member_scoring", score, selection_frame)
                    else:
                        earlier_advice, hidden = timed("member_scoring", early_score, selection_frame)
                        durations["member_score_overlap"] = hidden
                    snapshot, plan = pending_read.result()
            else:
                snapshot, plan = observe("initial_room_read")
            # Pending offers from earlier plugin versions can resume without
            # the nomination path. Check the current inventory before dispatch.
            if planner.scene_scope_issue(meta["name"], raw, snapshot):
                report["device_reference_conflict"] = True
                raise ValueError("A fixed scene cannot represent separate device requests")
            current = plan
            baseline = other_properties(snapshot, plan["members"])
            frame = planner.step_frame(meta, plan["revision"], plan, snapshot["observed_at"])
            if overlap:
                matched = fresh(selection_frame) and selection_frame == {
                    **frame, "observed_at": selection_frame["observed_at"]}
                report["selection_score_reused"] = matched
                if matched:
                    frame = selection_frame  # The vote keeps its original observation timestamp.
                else:
                    overlap = False
            # The plan revision fixes the targets. Keep their pre-change values in
            # the local ledger for reconciliation, including a lost response or restart.
            journal["initial"] = {"observed_at": snapshot["observed_at"], "changes": frame["steps"]}
            decisions = {}
            if frame["steps"]:
                advice = earlier_advice if overlap else timed("member_scoring", score, frame)
                decisions = planner.verified_actions(frame, advice)
            if not fresh(snapshot):
                raise ValueError("Original scoring observation expired")
            original = plan["observations"]
            report["initially_at_goal"] = len(plan["members"]) - len(frame["steps"])
            def identity(i):
                return {k: plan["members"][i][k] for k in ("label", "property", "channel")}

            can_group = write_lamps is not None and snapshot.get("group_lamp_power") is True
            units = list(execution_units(plan, can_group, snapshot.get("group_lamp_member_goals") is True))
            for offset, indices in enumerate(units):
                first = indices[0]
                report["unverified_member"] = identity(first)
                if submitted:
                    snapshot, current = observe("between_writes_room_reads")
                    indices = [i for i in indices if current["observations"][i] != plan["members"][i]["goal"]]
                    if not indices:
                        del report["unverified_member"]
                        continue
                    report["unverified_member"] = identity(indices[0])
                    if any(current["observations"][i] != original[i] for i in indices):
                        raise ValueError("State changed after scoring")
                if not fresh({"observed_at": frame["observed_at"]}):
                    # An earlier wave can already have completed a higher index.
                    # Score only the remaining work in registration order, while
                    # retaining the drift check on unchanged members in that tail.
                    done = {i for unit in units[:offset] for i in unit}
                    start = min(i for unit in units[offset:] for i in unit)
                    tail = [i for i in range(start, len(original)) if i not in done]
                    if any(current["observations"][i] != original[i] for i in tail):
                        raise ValueError("Remaining observations changed")
                    remaining = {"members": [plan["members"][i] for i in tail],
                                 "observations": [original[i] for i in tail]}
                    frame = planner.step_frame(meta, plan["revision"], remaining, snapshot["observed_at"])
                    decisions = planner.verified_actions(frame, timed("member_scoring", score, frame))
                if not fresh(snapshot) or not fresh({"observed_at": frame["observed_at"]}):
                    raise ValueError("Current read or member score is stale")

                jobs = []
                for i in indices:
                    member = plan["members"][i]
                    vote = decisions[member["label"], member["property"], member["channel"]]
                    jobs.append((room_batch.child_id(code, i), member, vote))
                with db:
                    if not submitted:
                        db.execute("UPDATE batches SET plan=? WHERE code=? AND state='running'",
                                   (json.dumps(journal), code))
                    db.executemany("INSERT INTO batch_items VALUES (?,?,?)", [
                        (code, i, json.dumps({"message": job[0], "status": "started"}))
                        for i, job in zip(indices, jobs, strict=True)])
                if not submitted:
                    durations["to_first_field_call"] = perf_counter_ns() - started
                submitted = True
                # Both samples use the reader's clock. Time spent here since the
                # last read sets a lower bound, even when the two hosts' clocks differ.
                # The field reader reports milliseconds, so round elapsed time down.
                elapsed_ms = (perf_counter_ns() - received_ns) // 1_000_000
                earliest_after_dispatch = last_sample + timedelta(milliseconds=elapsed_ms)
                contact_started = None
                field_started = perf_counter_ns()
                if len(jobs) > 1:
                    report["unverified_members"] = [identity(i) for i in indices]
                if len(jobs) == 1:
                    child, member, vote = jobs[0]
                    # A single unit in a larger job does not acknowledge the scene.
                    single_power = write_single_power is not None and len(units) == 1 and member["property"] == "power"
                    dispatch = write_single_power if single_power else write
                    indexed = [(0, timed("field_calls", dispatch, child, snapshot, member, vote))]
                elif jobs[0][1]["property"] == "power":
                    packet = f"{code}-lamps-{first}"
                    try:
                        receipts = timed("field_calls", write_lamps, packet, snapshot, jobs)
                    except room_batch.LampGroupPending as pending:
                        if isinstance(pending, room_batch.LampGroupBlocked):
                            report["field_group_status"] = "previous_power_unresolved"
                            report["blocked_lamp"] = pending.name
                        else:
                            report["field_group_status"] = "pending_reconciliation"
                        with db:
                            db.executemany("UPDATE batch_items SET data=? WHERE code=? AND seq=?", [
                                (json.dumps(pending.item(child)), code, index)
                                for index, (child, _, _) in zip(indices, jobs, strict=True)])
                        raise
                    if len(receipts) != len(jobs):
                        raise ValueError("Missing scene member receipts")
                    indexed = enumerate(receipts)
                else:
                    contact_started = perf_counter_ns()
                    indexed = contact_receipts(write, snapshot, jobs)
                missing = []
                for index, receipt in indexed:
                    i = indices[index]
                    child, member, _ = jobs[index]
                    if confirmed_member(child, member, receipt):
                        room_batch.record(db, code, i, receipt)
                        report["verified_writes"] += 1
                        durations.setdefault("to_first_verified_receipt", perf_counter_ns() - started)
                    else:
                        room_batch.record(db, code, i, {"message": child, "status": "unverified"})
                        missing.append(identity(i))
                if contact_started is not None:
                    durations["field_calls"] = durations.get("field_calls", 0) + perf_counter_ns() - contact_started
                report.setdefault("field_units", []).append({
                    "property": jobs[0][1]["property"], "members": len(jobs), "verified": len(jobs) - len(missing),
                    "elapsed_ms": round((perf_counter_ns() - field_started) / 1_000_000, 3),
                })
                if missing:
                    report["unverified_member"] = missing[0]
                    if len(jobs) > 1:
                        report["unverified_members"] = missing
                    raise ValueError("Child receipt not confirmed")
                del report["unverified_member"]
                report.pop("unverified_members", None)
            readback(baseline)
            report["complete"] = report["at_goal"] == report["targets"] and report["other_properties_unchanged"]
            report["status"] = "verified" if report["complete"] else "readback_mismatch"
        except errors:
            report["status"] = "requires_review" if submitted else "held"
            # An uncertain write can have reached the device. Observe once without resubmitting.
            if submitted:
                try:
                    readback(baseline)
                except errors:
                    pass
        durations["to_final_result"] = perf_counter_ns() - started
        report["timings_ms"] = {key: round(ns / 1_000_000, 3) for key, ns in durations.items()}
        journal["report"] = report
        with db:
            db.execute("UPDATE batches SET state=?,plan=? WHERE code=? AND state='running'",
                       (report["status"], json.dumps(journal), code))
    return report


def previous(db, policy, message, approved):
    row = db.execute("SELECT plan FROM batches WHERE actor=? AND thread=? AND source=?",
                     (policy["actor"], policy["thread"], message)).fetchone()
    if row:
        saved = json.loads(row["plan"])
        if saved.get("scene") == approved:
            return saved.get("report")
