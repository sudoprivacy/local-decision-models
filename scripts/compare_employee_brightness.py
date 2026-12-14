"""Replay captured employee messages and check the complete model-selected brightness receipt."""

import json


def evaluate(row, answer):
    action = answer["action"]
    target = row["label"]
    desired = row["action"]
    change = answer.get("room_brightness")
    passive = {"keep", "hold", "clarify", "help_request", "text_request", "future_rule", "unsupported"}
    if desired in {"passive", "no_partial_write"}:
        ok = action in passive and not change
    elif desired == "already":
        ok = action in {"keep", "hold"}
    else:
        ok = action == desired and answer.get("target") == target
    if row["goal"] is None:
        return ok, None
    mode = row["mode"]
    amount = row["goal"] if mode == "set" else abs(row["goal"] - row["before"])
    request = json.loads(row["frame"]["system"].split("\n", 1)[1])["room"]["brightness_request"]
    exact = (isinstance(change, dict) and answer.get("target") == target and
             change.get("before") == row["before"] and change.get("goal") == row["goal"] and
             change.get("mode") == mode and change.get("amount") == amount and
             {"literal": change.get("literal"), "value": amount} in request["amounts"])
    return ok, ok and exact


def compare(rows, submit, select, emit, arms=("registered", "without_templates")):
    for i, row in enumerate(rows):
        frame = row["frame"]
        schema, body = frame["system"].split("\n", 1)
        for arm in arms[::1 if i % 2 else -1]:
            select(row, arm)
            answer = submit(frame["user"], schema, json.loads(body))["answer"]
            if answer["executed"] is not False or answer["observed_at"] != json.loads(body)["room"]["observed_at"]:
                raise ValueError("Unmatched employee room observation")
            plan_ok, exact = evaluate(row, answer)
            emit({"suite": row["suite"], "case": row["case"], "arm": arm, "goal": row["action"],
                  "plan_ok": plan_ok, "receipt_ok": exact, "answer": answer})
