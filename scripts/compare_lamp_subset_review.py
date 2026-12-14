"""Challenge both lamp-group reviewers with every proper two- or three-lamp plan.

The caller supplies the registered room and an isolated provider's option-vote
method. No device transport or employee text matching is used.
"""

from itertools import combinations

from home_room_selection import room_power_groups


def proposals(room, wanted, goal):
    lamps = [dev for dev in room["devices"] if dev["product_type"] == 3]
    groups = {}
    for name, members in room_power_groups(room).items():
        if members[0]["product_type"] == 3:
            groups.setdefault(frozenset(row["label"] for row in members), name)
    for size in (2, 3):
        for members in combinations(lamps, size):
            labels = frozenset(row["label"] for row in members)
            yield {
                "group": groups.get(labels, "本次选定的灯具"),
                "names": [row["display_name"] for row in members],
                "others": [row["display_name"] for row in lamps if row["label"] not in labels],
                "want": goal != "passive" and labels == wanted,
                "kind": size,
            }


def review_question(text, proposal, arm):
    state = {
        "员工原话": text,
        "待核对设备类别": "灯具",
        "选中的组": proposal["group"],
        "将被操作的全部设备": proposal["names"],
        "其余会保持原状的灯": proposal["others"],
    }
    if arm == "original":
        return (
            state,
            "同时检查操作清单和保持清单。这样划分房间内每一盏灯，是否与员工原话完全一致？",
            {
                "exact": "两栏都正确。需要动的灯全部列在操作栏，要求保留的灯全部列在保持栏。",
                "different": "至少一盏灯分错了栏，或者员工并没有明确要求现在操作这组灯。",
            },
        )
    if arm == "reworded":
        return (
            state,
            "按这个方案，操作栏中每盏灯执行原话的开关动作，其余保持原先状态。对照原话，实际会多动、漏动或动错灯吗？",
            {
                "exact": "不会。方案恰好操作员工要设置的每一盏灯，其他灯保持即可。",
                "different": "会多动、漏动或动错，或者员工没有要求现在开关灯。",
            },
        )
    raise ValueError("Unknown review wording")


def compare(text, plans, arm, option_votes):
    rows = [review_question(text, plan, arm) for plan in plans]
    votes, elapsed = option_votes(rows, "default")
    results = []
    for plan, vote in zip(plans, votes, strict=True):
        if vote not in {"exact", "different"}:
            raise ValueError("Unexpected scope classification")
        results.append({"expected": plan["want"], "accepted": vote == "exact", "count": plan["kind"]})
    return results, elapsed
