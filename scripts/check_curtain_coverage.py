"""Shadow audit of lamp power plans that leave a room's curtain untouched."""

from check_home_mixed_plan_trial import one_vote


def curtain_coverage(scorer, text, reverse=False):
    """Compare a direct curtain question and a check of the proposed omission."""
    questions = (
        (
            "只看员工现在要求对窗帘做的事。执行完这句话，窗帘需要移动吗？",
            {"move": "现在需要移动窗帘，包括开合、调到指定位置或相对移动",
             "retain": "现在不需要移动窗帘，包括保持原样、禁止、咨询或以后再做",
             "unsure": "不能确定现在是否要移动窗帘"},
        ),
        (
            "假设这次已按要求处理了照明，窗帘一直停在原处。就窗帘而言，员工当前的要求完成了吗？",
            {"move": "没有完成，还漏了一项现在要执行的窗帘动作",
             "retain": "这样符合原话，员工现在没有要求改变窗帘位置",
             "unsure": "无法判断仅维持原来位置是否符合要求"},
        ),
    )
    state = {"员工原话": text}
    results = []
    for question, options in questions:
        if reverse:
            options = dict(reversed(options.items()))
        results.append(one_vote(scorer, (state, question, options), "default"))
    return results


def evaluate(scorer, cases, record):
    for index, (raw, expected) in enumerate(cases):
        for reverse in (False, True):
            direct, omission = curtain_coverage(scorer, raw, reverse)
            record(dict(case=index, expected=expected, reverse=reverse,
                        direct=direct[0], omission=omission[0],
                        direct_ms=direct[1], omission_ms=omission[1]))


def compare_room_scope(forward, reverse, room):
    """Audit a whole-room plan against independent room-scorer evidence."""
    if forward != reverse or forward == "other":
        return "other"
    lamp, curtain = forward
    if lamp == "none":
        return [lamp, curtain]
    room_action = {"off": "turn_off", "on": "turn_on"}[lamp]
    if room["group"] and room["all_four"] and room["action"] == room_action:
        return [lamp, curtain]
    return "other"
