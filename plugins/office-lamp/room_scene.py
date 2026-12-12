"""Run a reviewed site recipe using genuine member votes and the existing field clients."""

import http.client
import json
import sqlite3
from contextlib import closing

from openai import APIError

from . import office_scene_plan as planner
from . import room_batch


def describe(plan, names=None):
    grouped = {}
    for m in plan["members"]:
        key = m["property"], m["goal"]
        label = (names or {}).get(m["label"], m["label"])
        if m["channel"] is not None:
            label += f" 第{m['channel']}路"
        grouped.setdefault(key, []).append(label)
    parts = []
    for (prop, goal), labels in grouped.items():
        n = len(labels)
        if prop == "power":
            parts.append(f"{'打开' if goal else '关闭'} {n} 盏灯")
        elif prop == "channel_power":
            parts.append(f"{'闭合' if goal else '断开'} {n} 路触点")
        else:
            parts.append(f"{n} 幅窗帘调到 {goal}%")
        if names is not None:
            parts[-1] += "（" + "、".join(labels) + "）"
    return "、".join(parts)


def offer(policy, snapshot, result):
    if (result["target"], result["action"]) == ("room", "propose_plan"):
        steps = result["steps"]
        plan = planner.requested_plan(policy, steps, snapshot)
        names = {r["label"]: r.get("display_name") or r["label"] for r in snapshot["devices"]}
        return {"scene_id": "employee-request", "name": "本次设备操作", "description": "按这条消息操作",
                "requested_steps": steps, "plan_revision": plan["revision"], "display": describe(plan, names),
                "targets": len(plan["members"])}
    directory = planner.catalog(policy)
    meta, = (s for s in directory["scenes"] if s["id"] == result["scene_id"])
    if result["revision"] != directory["revision"] or result["action"] != "run_scene" or result["target"] != "scene":
        raise ValueError("Scene selection differs from the active catalog")
    plan = planner.registered_plan(policy, meta["id"], snapshot)
    recipe, = (s for s in policy["registered_scenes"] if s["id"] == meta["id"])
    names = None
    if any("labels" in step for step in recipe["steps"]):
        names = {r["label"]: r.get("display_name") or r["label"] for r in snapshot["devices"]}
    return {"scene_id": meta["id"], "name": meta["name"], "description": meta["description"],
            "catalog_revision": directory["revision"], "plan_revision": plan["revision"],
            "display": describe(plan, names), "targets": len(plan["members"])}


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


def run(policy, message, approved, *, read, fresh, score, write):
    """Read and score the complete change set before the first field submission."""
    report = {"targets": approved["targets"], "verified_writes": 0, "at_goal": None, "complete": False}
    with closing(room_batch.database()) as db:
        code = room_batch.start_confirmed(db, policy, message, {"scene": approved})
        if code is None:
            return previous(db, policy, message, approved) or {**report, "status": "already_claimed"}
        errors = (KeyError, TypeError, ValueError, OSError, sqlite3.Error, http.client.HTTPException, APIError)
        submitted = False

        def observe():
            sample = read()
            if not isinstance(sample, dict) or not fresh(sample):
                raise ValueError("Missing fresh room observation")
            if "requested_steps" in approved:
                plan = planner.requested_plan(policy, approved["requested_steps"], sample)
            else:
                plan = planner.registered_plan(policy, approved["scene_id"], sample)
            if plan["revision"] != approved["plan_revision"] or len(plan["members"]) != approved["targets"]:
                raise ValueError("Physical membership changed after review")
            return sample, plan

        def readback(baseline):
            sample, observed = observe()
            report["at_goal"] = sum(member["goal"] == value for member, value in
                                    zip(observed["members"], observed["observations"], strict=True))
            report["other_properties_unchanged"] = other_properties(sample, observed["members"]) == baseline

        try:
            if "requested_steps" in approved:
                meta = {"id": approved["scene_id"], "name": approved["name"], "description": approved["display"]}
            else:
                directory = planner.catalog(policy)
                meta, = (s for s in directory["scenes"] if s["id"] == approved["scene_id"])
                if directory["revision"] != approved["catalog_revision"]:
                    raise ValueError("Scene changed after review")
            snapshot, plan = observe()
            current = plan
            baseline = other_properties(snapshot, plan["members"])
            frame = planner.step_frame(meta, plan["revision"], plan, snapshot["observed_at"])
            decisions = planner.verified_actions(frame, score(frame)) if frame["steps"] else {}
            if not fresh(snapshot):
                raise ValueError("Original scoring observation expired")
            original = plan["observations"]
            report["initially_at_goal"] = len(plan["members"]) - len(frame["steps"])
            for i, member in enumerate(plan["members"]):
                goal, before = member["goal"], original[i]
                if before == goal:
                    continue
                report["unverified_member"] = {k: member[k] for k in ("label", "property", "channel")}
                if submitted:
                    snapshot, current = observe()
                    if current["observations"][i] == goal:
                        report.pop("unverified_member", None)
                        continue
                    if current["observations"][i] != before:
                        raise ValueError("State changed after scoring")
                if not fresh({"observed_at": frame["observed_at"]}):
                    remaining = {"members": plan["members"][i:], "observations": original[i:]}
                    # Only issue a new vote if all remaining initial states still match this read.
                    if current["observations"][i:] != original[i:]:
                        raise ValueError("Remaining observations changed")
                    frame = planner.step_frame(meta, plan["revision"], remaining, snapshot["observed_at"])
                    decisions = planner.verified_actions(frame, score(frame))
                if not fresh(snapshot) or not fresh({"observed_at": frame["observed_at"]}):
                    raise ValueError("Current read or member score is stale")
                key = member["label"], member["property"], member["channel"]
                child = room_batch.child_id(code, i)
                room_batch.insert_item(db, code, i, {"message": child, "status": "started"})
                submitted = True
                receipt = write(child, snapshot, member, decisions[key])
                statuses = {"power": "power_observed", "position_percent": "position_observed",
                            "channel_power": "contact_observed"}
                after_field = {"power": "power_after", "position_percent": "position_after",
                               "channel_power": "contact_after"}[member["property"]]
                if (not isinstance(receipt, dict) or receipt.get("message") != child
                        or receipt.get("status") != statuses[member["property"]]
                        or type(receipt.get(after_field)) is not type(goal) or receipt[after_field] != goal
                        or receipt.get("gateway_ack") is not True or receipt.get("executed") is not True):
                    room_batch.record(db, code, i, {"message": child, "status": "unverified"})
                    raise ValueError("Child receipt not confirmed")
                room_batch.record(db, code, i, receipt)
                report["verified_writes"] += 1
                del report["unverified_member"]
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
        with db:
            db.execute("UPDATE batches SET state=?,plan=? WHERE code=? AND state='running'",
                       (report["status"], json.dumps({"scene": approved, "report": report}), code))
    return report


def previous(db, policy, message, approved):
    row = db.execute("SELECT plan FROM batches WHERE actor=? AND thread=? AND source=?",
                     (policy["actor"], policy["thread"], message)).fetchone()
    if row:
        saved = json.loads(row["plan"])
        if saved.get("scene") == approved:
            return saved.get("report")
