"""Offline plan scoring for rooms with lamps and endpoint-controlled curtains."""

from check_home_mixed_plan_trial import one_vote
from home_room_request_purpose import purpose_question


COVERAGE = {
    "covered": "原话的每个即时操作都可以用灯电源和窗帘两个端点完整表达，不需要其他属性。",
    "other": "还要修改亮度、色温、中间行程、其他设备或建立规则，或者要求未说清，需要补全方案。",
}
LAMP = {"on": "要求打开这盏灯", "off": "要求关闭这盏灯", "keep": "没有要求改变这盏灯的电源"}
CURTAIN = {"open": "要求把这幅窗帘完全拉开", "close": "要求把这幅窗帘完全合上", "keep": "没有要求移动这幅窗帘"}


def component_questions(raw, devices, reverse=False):
    """Use the same prompt and option meanings in training and held-out scoring."""
    if not isinstance(raw, str) or not raw.strip() or not devices:
        raise ValueError("An original request and a populated room are required")
    room = []
    names = set()
    for device in devices:
        name = device.get("display_name")
        product = device.get("product_type")
        if (not isinstance(name, str) or not name.strip() or name in names
                or product not in (3, 6) or not isinstance(device.get("state"), dict)):
            raise ValueError("Each lamp or curtain needs a unique name and its observed state")
        room.append({"名称": name, "类别": "灯" if product == 3 else "窗帘", "现状": device["state"]})
        names.add(name)

    state = {"员工原话": raw, "房间": room}
    questions = [(state, "以下哪一项描述原话所要求的全部操作？", COVERAGE)]
    for device in room:
        choices = LAMP if device["类别"] == "灯" else CURTAIN
        questions.append((
            {**state, "本项设备": device["名称"]},
            "只看本项设备，员工原话明确指定什么动作？其他设备另行核对。",
            choices,
        ))
    return [(frame, question, dict(reversed(opts.items())) if reverse else dict(opts))
            for frame, question, opts in questions]


def component_plan(scorer, raw, devices, reverse=False):
    specs = component_questions(raw, devices, reverse)
    purpose, elapsed = one_vote(scorer, purpose_question(raw), "purpose")
    if purpose != "operate":
        return ["keep"] * len(devices), elapsed, purpose, None, []

    votes, cost = scorer.option_votes(specs, "default")
    coverage, *entries = votes
    supported = coverage == "covered" and len(entries) == len(devices) and all(
        entry in spec[2] for entry, spec in zip(entries, specs[1:])
    )
    return entries if supported else "other", elapsed + cost, purpose, coverage, entries
