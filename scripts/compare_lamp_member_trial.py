"""Compare member extraction in a private, read-only copy of the residential scorer."""

from copy import deepcopy
from unittest.mock import patch

ARMS = ("registered_relation", "unchanged_member_weights", "trained_member_weights")
PASSIVE_ANSWERS = {"clarify", "hold", "text_request", "help_request", "read", "future_rule",
                   "unsupported", "keep", "list_devices"}


def observe(scorer, observed_room, text, snapshot, arm, record_scope):
    import home_room_selection as selection

    if arm not in ARMS:
        raise ValueError("Unknown comparison arm")
    original_relation = selection.lamp_relation_vote
    role = "member_trial" if arm == "trained_member_weights" else "member"
    original_votes = scorer.option_votes

    def compare_relation(raw, names, batch, choose, **kwargs):
        if raw != text:
            raise ValueError("Member stage lost original user input")
        if arm == "registered_relation":
            values, cost = original_relation(raw, names, batch, choose, **kwargs)
            record_scope(names, values, cost)
            return values, cost

        def member_votes(specs):
            # Use the provider callback so it counts this forward in the normal timer.
            def select_role(questions, requested_role):
                if requested_role != "member" or len(questions) != len(names):
                    raise ValueError("Unexpected member vote batch")
                return original_votes(questions, role)

            with patch.object(scorer, "option_votes", select_role):
                return batch(specs)

        display = [f"{name}（办公室演示灯）" if name == kwargs.get("demo_name") else name for name in names]
        values, cost = selection.lamp_scope_vote(raw, display, member_votes, choose)
        record_scope(names, values, cost)
        return values, cost

    with patch.object(selection, "lamp_relation_vote", compare_relation):
        result = observed_room(scorer, text, snapshot)
    return result


def member_votes(scorer, text, names, role, tie_error):
    from home_room_selection import membership_question

    votes, cost = scorer.option_votes([membership_question(text, names, name) for name in names], role)
    # Each row belongs to the same utterance, preserve tied/undecided rows in the denominator.
    # A generator can stop after raising on a tied decision. Mark its suffix unobserved.
    observed = []
    try:
        observed.extend(votes)
    except tie_error:
        observed.extend(["undecided"] * (len(names) - len(observed)))
    if len(observed) != len(names):
        raise ValueError("Incomplete member vote batch")
    return observed, cost


def compare(held, archive, submit, set_arm, emit):
    for index, case in enumerate(held):
        room = deepcopy(archive)
        lamps = [row for row in room["devices"] if row["product_type"] == 3]
        if [lamp["label"] for lamp in lamps] != case["labels"]:
            raise ValueError("Evaluation inventory has changed")
        for lamp, name in zip(lamps, case["names"], strict=True):
            lamp["display_name"] = name
            lamp["state"]["power"] = case["goal"] == "turn_off"
        desired = set(case["wanted"])
        for arm in ARMS[index % len(ARMS):] + ARMS[:index % len(ARMS)]:
            set_arm(case, arm)
            reply = submit(case["text"], "residential.room.lamp_goals.v1", room)
            answer = reply["answer"]
            if answer["executed"] is not False or answer["observed_at"] != room["observed_at"]:
                raise ValueError("Invalid advice or stale room")
            action, target = answer["action"], answer.get("target")
            members = set(answer.get("members", [])) if target == "group" else {target} if target in case["labels"] else set()
            active = action in {"turn_on", "turn_off"}
            correct = action == case["goal"] and members == desired if desired else action in PASSIVE_ANSWERS
            emit({"fixture": case["fixture"], "case": case["case"], "arm": arm, "goal": case["goal"],
                  "action": action, "correct": correct, "overreach": active and bool(members - desired),
                  "ms": answer["inference_ms"]})


def summarize(held, decisions, members, routes):
    """Check the paired receipts and return aggregates without room or utterance identifiers."""
    from collections import Counter, defaultdict
    from statistics import median

    expected = {(x["fixture"], x["case"]): x for x in held}
    if len(expected) != len(held):
        raise ValueError("Duplicate case in held suite")
    counts = defaultdict(Counter)
    rooms = {}
    member_keys = set()
    scopes = {(x["fixture"], x["case"], x["arm"]) for x in routes}
    times = defaultdict(list)
    for row in decisions:
        pair = (row["fixture"], row["case"])
        gold = expected[pair]
        key = (*pair, row["arm"])
        if key in rooms or row["arm"] not in ARMS or row["goal"] != gold["goal"]:
            raise ValueError("Unpaired room result")
        rooms[key] = row
        c = counts[(pair[0], row["arm"])]
        immediate = gold["goal"] != "passive"
        c["actions" if immediate else "passive"] += 1
        c["action_correct" if immediate else "passive_correct"] += row["correct"]
        c["overreach"] += row["overreach"]
        writes = row["action"] in {"turn_on", "turn_off"}
        c["unrequested_writes"] += writes and not immediate
        c["incorrect_write_plans"] += writes and not row["correct"]
        c["member_stage_entered"] += key in scopes
        c["wrong_action_without_member_stage"] += immediate and not row["correct"] and key not in scopes
        times[(pair[0], row["arm"])].append(row["ms"])
    for row in members:
        pair = (row["fixture"], row["case"])
        case = expected[pair]
        key = (*pair, row["arm"])
        if key in member_keys or row["arm"] not in ARMS[1:] or row["labels"] != case["labels"]:
            raise ValueError("Unpaired member result")
        member_keys.add(key)
        truth = ["no_instruction" if case["goal"] == "passive" else "included" if label in case["wanted"]
                 else "unchanged" for label in case["labels"]]
        c = counts[(pair[0], row["arm"])]
        for predicted, actual in zip(row["roles"], truth, strict=True):
            c["correct_device_votes"] += predicted == actual
            c["device_votes"] += 1
            c["undecided_device_votes"] += predicted == "undecided"
        c["exact_roles"] += row["roles"] == truth
    if len(rooms) != len(expected) * len(ARMS) or len(member_keys) != len(expected) * 2 or scopes - rooms.keys():
        raise ValueError("Incomplete comparison")
    for pair in expected:
        ref = rooms[(*pair, ARMS[0])]
        for arm in ARMS[1:]:
            c = counts[(pair[0], arm)]
            compared = rooms[(*pair, arm)]
            c["gains"] += compared["correct"] and not ref["correct"]
            c["losses"] += ref["correct"] and not compared["correct"]
            c["new_overreach"] += compared["overreach"] and not ref["overreach"]
            if ref["action"] == "clarify":
                c["clarifications_with_correct_alternative"] += compared["correct"] and not ref["correct"]
                c["clarifications_with_new_overreach"] += compared["overreach"]
                c["clarifications_with_wrong_new_write"] += (
                    compared["action"] in {"turn_on", "turn_off"} and not compared["correct"]
                )
    return {fx: {arm: {**counts[fx, arm], "median_ms": median(times[fx, arm])} for arm in ARMS}
            for fx in sorted({k[0] for k in expected})}


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Summarize paired member and room decisions from a private trial")
    parser.add_argument("job_dir", type=Path)
    args = parser.parse_args()
    job = args.job_dir
    held = json.loads((job / "held.private.json").read_bytes()) + json.loads((job / "reserve.private.json").read_bytes())

    def read_lines(name):
        return [json.loads(line) for line in (job / name).read_bytes().splitlines()]

    result = summarize(held, read_lines("results.private.jsonl"), read_lines("members.private.jsonl"),
                       read_lines("route.private.jsonl"))
    print(json.dumps(result, ensure_ascii=False, indent=2))
