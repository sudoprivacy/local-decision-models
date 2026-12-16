"""Isolated exact-set checks with one controlled fault per counterfactual.

The study supplies hypothetical plans to the reviewer only. It never supplies a
target to the planner, alters a decision, or dispatches a device command.
"""
from home_room_selection import select_power_group


def original(text, snapshot, members, action):
    """Capture the actual final review from the production selector."""
    captured = []
    lamps = [r for r in snapshot["devices"] if r["product_type"] == 3]
    eligible = {r["label"] for r in lamps}
    if not (2 <= len(members) <= len(lamps) and set(members) <= eligible and len(set(members)) == len(members)):
        raise ValueError("Choose a registered group")
    if action not in ("turn_on", "turn_off"):
        raise ValueError("Expected a uniform direction")

    def ballot(raw, names):
        if raw != text or names != [r.get("display_name", r["label"]) for r in lamps]:
            raise ValueError("Unexpected roster")
        return [action if r["label"] in members else "preserve" for r in lamps], 0

    def capture(state, question, options):
        captured.append((state, question, options))
        return "different", 0

    reply = select_power_group(text, snapshot, capture, member_batch=ballot,
                               device_class="lamp", use_member_direction=True)
    if reply["action"] != "clarify" or len(captured) != 1 or "exact" not in captured[0][2]:
        raise ValueError("Could not obtain the original review")
    return captured[0]


def questions(text, snapshot, members, action):
    initial = original(text, snapshot, members, action)
    state = initial[0]
    targets = state["将被操作的全部设备"]
    preserve = state.get("其余会保持原状的灯", [])
    if len(targets) != len(members) or len(set(targets + preserve)) != len(targets) + len(preserve):
        raise ValueError("Inconsistent room names")
    verb = {"turn_on": "打开", "turn_off": "关闭"}[action]
    plan = {"员工原话": text, "准备立即执行": {verb: targets, "不动": preserve}}
    audit = (plan, "逐一比较，原话要求的动作、每一盏灯和执行时间是否和这个方案全部吻合？",
             {"exact": "现在就应按此方案操作，目标、方向都正确，所有要求完整无遗漏",
              "different": "不应执行，改错灯、改错方向、有遗漏、需要等候或根本没有委托操作"})
    table = {"员工原话": text, "房间每盏灯的拟执行动作":
             {**{name: verb for name in targets}, **{name: "保持不变" for name in preserve}}}
    contrast = (table, "根据用户要求，逐个核对本次操作。这张表有错误吗？",
                {"different": "有错误，或没有要求立即这样做",
                 "exact": "准确无误地满足了全部要求"})
    alternatives = ({**state, "统一动作": verb}, "这个方案是否完整地执行了原话要求的即时开关操作？",
                    {"exact": "应当立即执行，操作和保留的设备、开关方向都正确",
                     "different": "有设备分错、动作错误、遗漏，或者没有要现在执行"})
    return initial, audit, contrast, alternatives


def counterexamples(roster, members, action):
    roster = tuple(roster)
    ids = set(members)
    if len(set(roster)) != len(roster) or not 2 <= len(ids) <= len(roster) or not ids.issubset(roster):
        raise ValueError("Invalid room coverage")
    opposite = {"turn_on": "turn_off", "turn_off": "turn_on"}[action]
    yield "exact", ids, action
    yield "reverse", ids, opposite
    keep = next((n for n in roster if n not in ids), None)
    drop = next(n for n in roster if n in ids)
    if len(ids) > 2:
        yield "omit", ids - {drop}, action
    if keep is not None:
        yield "extra", ids | {keep}, action
        yield "swap", (ids - {drop}) | {keep}, action


def summary(rows):
    """Preserve direction, wrong-device and ineligible-request mistakes separately."""
    from collections import Counter

    expected = Counter(exact=142, reverse=142, extra=106, swap=106, omit=78, negative=140)
    scores = {case: [0] * 4 for case in expected}
    observed = Counter()
    groups = {}
    for index, row in enumerate(rows):
        case, votes = row["case"], row["verdicts"]
        if index != row["i"] or type(row["i"]) is not int or case not in expected:
            raise ValueError("Unexpected comparison index or label")
        if len(votes) != 4 or not all(type(vote) is bool for vote in votes):
            raise ValueError("All four independent views are required")
        if row["direction"] not in {"turn_on", "turn_off"}:
            raise ValueError("Unexpected power direction")
        bucket = groups.setdefault((row["kind"], row["ix"]), {})
        if case in bucket:
            raise ValueError("Duplicate counterfactual")
        bucket[case] = row["direction"]
        observed[case] += 1
        for column, accepted in enumerate(votes):
            scores[case][column] += accepted
    if observed != expected:
        raise ValueError("Incomplete final review suite")
    for item in groups.values():
        if set(item) == {"negative"}:
            continue
        if set(item) not in ({"exact", "reverse", "omit"}, {"exact", "reverse", "extra", "swap"},
                             {"exact", "reverse", "omit", "extra", "swap"}):
            raise ValueError("Incomplete or mixed contrast")
        if any((v == item["exact"]) == (k == "reverse") for k, v in item.items()):
            raise ValueError("One opposite action required")
    return {kind: {"rows": expected[kind], "accepted": values} for kind, values in scores.items()}


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replies", type=Path)
    with parser.parse_args().replies.open(encoding="utf8") as stream:
        print(json.dumps(summary(map(json.loads, stream)), sort_keys=True))
