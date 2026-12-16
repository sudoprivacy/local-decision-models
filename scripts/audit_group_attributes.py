"""Score alternative fourth questions on fixed power plans, never on a live device."""

from collections import Counter

from home_lamp_coverage import complete_group_specs
from home_lamp_effects import uniform_power_spec
from home_room_selection import room_power_groups


def comparisons(text, state, action, roster):
    """Hold the other three votes and the proposed device set constant."""
    base = complete_group_specs(text, state, action)
    table = base[1][0]
    if Counter(roster) != Counter(table["房间每盏灯的拟执行动作"].keys()):
        raise ValueError("Incomplete room coverage")
    extra = (
        {"员工原话": text},
        "只看用户希望变化的内容，有没有开关灯具电源以外的要求？注意名称里的编号不是亮度值。",
        {"different": "另需调整明暗、色温、其他设备或安排后续操作，或没有委托改变灯具电源",
         "exact": "只需要开灯或关灯。保持其余设备原样也属于这一类"},
    )
    choice = (
        {"员工原话": text},
        "按用户原本要求，现在要办哪些事？",
        {"exact": "仅执行一种灯具电源操作，可以指定多盏、全部或排除部分灯",
         "attribute": "包括亮度、颜色、色温、其他属性或其他类别的设备",
         "mixed": "有的灯要开，有的灯要关，或有后续操作",
         "passive": "并未要求立即实际操作，或者还不明确"},
    )
    coverage = (
        {**table, "各灯亮度和色温设置": "不变", "其他设备": "不动"},
        "实际照表操作后，还有用户明确要求改变却没办到的事吗？",
        {"different": "另有要求，或表中的处理和原话不一致，或用户没要求现在动手",
         "exact": "整句话要求的事已全部办到"},
    )
    return tuple((*base, fourth) for fourth in (uniform_power_spec(text), extra, choice, coverage))


def score(text, roster, targets, action, option_votes):
    wanted = set(targets)
    if len(wanted) < 2 or len(wanted) != len(targets) or not wanted.issubset(roster):
        raise ValueError("Invalid target list")
    groups = room_power_groups({"devices": [
        {"display_name": n, "label": str(i), "product_type": 3} for i, n in enumerate(roster)
    ]})
    name = next((k for k, rows in groups.items() if {r["display_name"] for r in rows} == wanted),
                "本次选定的灯具")
    state = {"员工原话": text, "待核对设备类别": "灯具", "选中的组": name,
             "将被操作的全部设备": [n for n in roster if n in wanted]}
    if name != "全部灯具":
        state["其余会保持原状的灯"] = [n for n in roster if n not in wanted]
    results = []
    for specs in comparisons(text, state, action, roster):
        answers, ms = option_votes(specs, "default")
        votes = list(answers)
        if len(votes) != len(specs) or any(v not in spec[2] for v, spec in zip(votes, specs)):
            raise ValueError("Incomplete review result")
        results.append((votes, ms))
    return results


def contrast_cases(roster):
    """Paired tests: same subjects, with and without an additional goal."""
    if len(roster) != 4 or len(set(roster)) != 4:
        raise ValueError("Four unique names required")
    for i, a in enumerate(roster):
        b = roster[(i + 1) % 4]
        for verb, action in (("打开", "turn_on"), ("关掉", "turn_off")):
            for scope, request, targets in (
                ("pair", f"把{a}和{b}一块儿{verb}", (a, b)),
                ("except", f"{a}留着，剩下的灯麻烦都{verb}", tuple(n for n in roster if n != a)),
                ("room", f"屋里的灯能不能帮我统统{verb}", tuple(roster)),
            ):
                lamp = targets[0]
                yield scope, request, targets, action
                yield "unchanged", request + "，亮度和色温照旧", targets, action
                yield "value", request + f"，顺便把{lamp}设到四成亮", targets, action
                yield "temperature", request + f"，另外{lamp}的色温要调到3500K", targets, action
                yield "curtain", request + "，再把窗帘放到三成", targets, action
                yield "deny", "我没说要" + request + "，都别动", targets, action
                yield "quoted", "别人问我怎么才能" + request + "，帮我解释一下", targets, action
                yield "later", request + "，等我进门再动手", targets, action
