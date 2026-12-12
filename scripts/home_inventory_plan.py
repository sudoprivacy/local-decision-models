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


def curtain_goal_question(text, lamps, curtain, reverse):
    options = {0: "让帘布完全合上", 50: "把窗帘停在半开处", 100: "让帘布完全拉开",
               None: "窗帘不用动", "other": "其他目标、时机或不明确"}
    return question(text, lamps, curtain, options, reverse,
                    "只看窗帘本身，原话现在要求它达到什么位置？灯的任务单独核对。")


def coverage_question(text, lamps, curtain, reverse):
    options = {"supported": "现在要做的每一项都能办完",
               "missing": "至少有一项做不到，不能先做其中一部分",
               "defer": "这句话没有交代现在直接执行"}
    return question(text, lamps, curtain, options, reverse,
                    "此工具仅可让一个或多个灯统一开或关，且可将这幅窗帘完全合上、开一半或全开。"
                    "对照整句要求、房间里列出的目标和工具能力，现在能否完整办完？")


def consistent_plan(votes):
    members, first, opposite_members, opposite, motor, opposite_motor = votes
    if (members != opposite_members or first is None or opposite is None or first[0] is not opposite[0]
            or motor != opposite_motor or motor == "other"):
        return None
    proposed = {first[1], opposite[1]}
    if motor not in proposed or len(proposed) > 1 and (None not in proposed or motor is None):
        return None
    return combine_axes(members, (first[0], motor))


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
