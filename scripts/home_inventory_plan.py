"""Select complete lamp and curtain plans from bounded, inventory-derived candidates."""

from itertools import combinations, product


def room_targets(snapshot):
    lamps = {}
    curtains = []
    for row in snapshot["devices"]:
        if row["product_type"] == 3:
            label = row["label"]
            if label in lamps:
                raise ValueError("Duplicate lamp label")
            lamps[label] = row.get("display_name") or label
        elif row["product_type"] == 6:
            curtains.append(row["label"])
    if not 1 <= len(lamps) <= 4 or len(set(lamps.values())) != len(lamps) or len(curtains) != 1:
        raise ValueError("Expected one registered curtain and one to four distinct lamps")
    return lamps, curtains[0]


def lamp_sets(lamps):
    return [tuple(sorted(c)) for n in range(1, len(lamps) + 1) for c in combinations(lamps, n)]


def describe_curtain(goal):
    return {None: "窗帘保持原状", 0: "窗帘完全合拢", 50: "窗帘移到一半", 100: "窗帘完全拉开"}[goal]


def power_text(power):
    return {None: "全部灯具保持原状", True: "打开所选灯具", False: "关闭所选灯具"}[power]


def candidate_text(plan, lamps):
    members, power, curtain = plan
    first = "、".join(lamps[m] for m in members)
    if members:
        first = ("打开" if power else "关闭") + first
        if len(members) != len(lamps):
            first += "，其余灯保持原状"
    else:
        first = power_text(None)
    return first + "，" + describe_curtain(curtain)


def question(text, lamps, curtain, choices, reverse, prompt):
    state = {"员工原话": text, "房间灯具": list(lamps.values()), "房间窗帘": curtain}
    if reverse:
        choices = dict(reversed(choices.items()))
    return state, prompt, choices


HOLD = "这里没有准确完整的即时操作方案，暂不执行"


def axes(text, lamps, curtain, reverse):
    scopes = {key: "、".join(lamps[k] for k in key) for key in lamp_sets(lamps)}
    scopes[()] = "没有灯具需要立即开关"
    actions = {(p, c): power_text(p) + "，" + describe_curtain(c)
               for p, c in product((True, False, None), (None, 0, 50, 100)) if (p, c) != (None, None)}
    actions[None] = HOLD
    return [question(text, lamps, curtain, scopes, reverse, "灯具这一项，请只选现在要改变电源的完整灯具名单。"),
            question(text, lamps, curtain, actions, reverse, "结合原话，灯和窗帘这两项分别要做什么才能完整办完？")]


def combine_axes(members, action):
    if action is None:
        return None
    power, curtain = action
    if bool(members) != (power is not None):
        return None
    return members, power, curtain


def shortlist_questions(text, lamps, curtain, reverse):
    subsets = lamp_sets(lamps)
    # Each page includes a genuine abstention. Every complete plan is available
    # regardless of how the employee phrased the request or how devices are ordered.
    for power, position in product((True, False), (None, 0, 50, 100)):
        options = {(group, power, position): candidate_text((group, power, position), lamps) for group in subsets}
        options[None] = HOLD
        yield question(text, lamps, curtain, options, reverse, "假如只按一个方案办，哪一个能完整满足员工现在的要求？")


def final_question(text, lamps, curtain, candidates, reverse):
    options = {plan: candidate_text(plan, lamps) for plan in candidates if plan is not None}
    for position in (0, 50, 100):
        plan = ((), None, position)
        options[plan] = candidate_text(plan, lamps)
    options[None] = HOLD
    return question(text, lamps, curtain, options, reverse, "按整段原话办事，最终选哪份完整操作清单？")


def steps(plan, curtain):
    if plan is None:
        return []
    members, power, position = plan
    result = []
    if members:
        result.append({"targets": "room_lamps", "labels": list(members), "goal": power})
    if position is not None:
        result.append({"targets": "room_curtains", "labels": [curtain], "goal": position})
    return result
