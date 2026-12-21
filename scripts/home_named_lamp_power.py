"""Offline named-lamp scope study. No actions, device calls or permission changes."""

import re

from home_family_review_cases import assert_disjoint, normalized

ROLES = ("named", "rest", "room")
FIT = ("梳妆灯2", "柜顶灯1", "书柜灯带2", "玄关灯带1", "园艺壁灯2", "水晶吊灯1", "沙发灯3", "过道灯4")
TEST = ("窗台顶灯1", "挂毯灯2", "茶桌灯带3", "台面射灯4")

# Each row uses exactly the same named fixture and direction across different
# scopes. 'hold' includes requests outside this experiment's power-only task.
FIT_BLOCKS = {
    "named": (
        "请你把{}给{v}吧", "{}麻烦你{v}下", "现在就{v}{}", "给我{s}一下{}可以嘛",
        "你能不能{v}{}啊", "能帮忙把{}给{v}了么", "请让{}{a}啊", "麻烦把{}{l}吧",
        "辛苦你{v}一下{}", "把{}给我{s}了呗", "请把{}也{v}，谢谢你", "{}给我{l}，辛苦了",
        "让{}马上{a}", "只需要{v}{}就行", "其他先别管，把{}{v}", "可不可以帮我把{}的电源{v}",
        "{}帮我{s}一下啦", "请{v}{}，别的维持原样", "{}现在给我{v}就好", "请直接{l}{}",
    ),
    "rest": (
        "除了{}其余灯都{v}", "{}不要动，别的灯全{v}", "把灯全部{v}，但{}除外", "留着{}别管，其他的帮我{s}了吧",
        "别碰{}，剩下的灯一块儿{v}", "房间的灯都给我{l}，唯独{}不要变", "让其余灯都{a}，{}保持原状",
        "先把其他的灯{s}一下，留{}不动", "不包括{}，请把这里的灯都{v}", "{}以外的灯麻烦全部{v}",
    ),
    "room": (
        "包括{}在内，所有灯都{v}", "记得{}也算上，给我{v}全部灯", "把每一盏灯都{v}，别忘了{}",
        "所有灯都{s}，{}也一样", "给我把{}和别的灯全{l}", "全屋一起{v}，{}也要{s}",
        "连{}也一起，所有的照明全{v}", "让屋里全部的灯都{a}，包含{}", "{}和其余所有灯一起{v}",
        "每盏灯都{v}，连{}也得{s}",
    ),
    "hold": (
        "不要{v}{}", "你能告诉我怎样{v}{}吗", "我说的是不要{v}{}", "我什么时候让你{v}{}了",
        "请你把{}给{v}吧，等等先算了", "能帮我写一句{v}{}的文案吗", "她希望你把{}{v}",
        "假如把{}{v}呢", "十分钟后再{v}{}", "明晚六点记得{v}{}", "刚才有{v}{}吗",
        "给{}的提示音{s}一下", "麻烦把{}的自动感应{v}", "你能不能{v}{}的定时功能啊",
        "给我把{}的夜灯模式{v}吧", "请让{}的指示灯{a}啊", "请{v}{}的断电记忆",
        "请把{}{v}并把亮度改到一半", "现在{v}{}，然后拉上窗帘", "先{s}一下{}再把别的灯调暖些",
        "请把{}和门厅主灯一块儿{v}", "请把{}也{v}，还有床头的那盏", "{}麻烦你{v}下，不对，先别动",
        "我想知道怎么给{}的电源{s}一下", "把{}{v}这几个字翻译一下", "别误会我可没让你把{}{l}",
        "把{}{v}先记下来", "请你解释一下全屋{v}的意思，包含{}在内", "除了{}其他灯都先别{s}",
        "能不能{v}{}，我只是问问", "如果有人就{v}{}", "你先不用让{}{a}",
    ),
}
TEST_BLOCKS = {
    "named": (
        "{}能顺便帮忙{v}一下嘛", "这会儿可以帮我把{}{l}么", "我这边想让{}{a}哈", "辛苦啦，{v}{}呗",
        "就{s}{}，旁边的都不碰", "可以替我把{}{v}吗", "麻烦{}这盏现在{s}一下", "帮我{v}{}的电源行不",
    ),
    "rest": (
        "{}先照旧，剩下的全给我{v}哈", "我只想留{}不动，其余灯都{l}", "全房{s}灯，唯独别碰{}",
        "除了{}这一个，其他照明麻烦一起{v}吧",
    ),
    "room": (
        "屋内所有照明统一{v}，算上{}那盏", "别落下{}，帮我{s}一下这屋里全部的灯",
        "每盏灯都得{l}，{}也不例外", "含{}在内的灯统统{v}吧",
    ),
    "hold": (
        "能不能教我把{}{v}呀", "我想问{v}{}要说什么", "不是让你去{v}{}", "劳烦先别{s}{}哈",
        "它说要{v}{}", "请代写一条{v}{}的口令", "回头再让{}{a}", "到晚上九点半把{}{v}",
        "{}能顺便帮忙{v}一下嘛，还是等等吧", "我没有要你把{}{l}啊", "可不可以替我把{}的呼吸效果{v}啊",
        "帮忙{v}{}的过热保护行不", "{}那个小夜灯的设置可以{s}一下么", "让{}的状态灯{a}哈",
        "帮忙把{}和餐厅大灯都{v}了哈", "替我把{}{v}再改成三千开", "人离开后给我{v}{}",
        "所有灯都先不要{v}，{}也算", "{}不碰，剩下的明天全{v}", "我想确认下你刚才有没有{v}{}",
    ),
}


def examples(names, blocks):
    for lamp in names:
        for direction, verb, short, light, result in [
            ("on", "打开", "开", "点亮", "亮起来"), ("off", "关闭", "关", "熄灭", "灭掉"),
        ]:
            for role, templates in blocks.items():
                for template in templates:
                    raw = template.format(lamp, v=verb, s=short, l=light, a=result)
                    yield role, "hold" if role == "hold" else direction, raw


def split(replay=()):
    train = list(examples(FIT, FIT_BLOCKS))
    held = list(examples(TEST, TEST_BLOCKS))
    assert_disjoint(train, held + list(replay))
    for rows in (train, held):
        if len(set(normalized(row[2]) for row in rows)) != len(rows):
            raise ValueError("Duplicate normalized request")
    return train, held


def fit_named(features, labels):
    from home_lamp_layer_training import _fit
    return _fit(features, labels, ROLES)


def load_named(path, digest):
    from home_lamp_layer_review import _load
    return _load(path, digest, ROLES)


def bind_one(raw, catalog):
    """Return a single distinct catalog index, independent of any action or direction."""
    names = [normalized(name) for name in catalog]
    if len(names) < 2 or not all(names) or len(set(names)) != len(names):
        raise ValueError("Ambiguous lamp names")
    text = normalized(raw)
    hits = [i for i, name in enumerate(names) if re.search(re.escape(name) + r"(?![0-9])", text)]
    return hits[0] if len(hits) == 1 else None


def interpret(raw, catalog, vote):
    """Convert one role vote to a comparable set of indices for scoring only."""
    if vote in (None, "hold/hold"):
        return None
    role, op = vote.split("/")
    if role not in ROLES or op not in ("on", "off"):
        raise ValueError("Unknown named-lamp vote")
    i = bind_one(raw, catalog)
    if i is None:
        return None
    room = frozenset(range(len(catalog)))
    ids = {"named": frozenset({i}), "rest": room - {i}, "room": room}
    return op, ids[role]


def compare_named_candidate(raw, room, purpose, vote, member_batch, *, opening_members=None):
    """Offline selector experiment. A caller must still apply the normal final reviews.

    Ask the original member model to evaluate the full inventory. Its direction
    and every member must agree independently. Return the cost even on fallback.
    """
    if purpose != "operate" or vote not in ("named/on", "named/off") or not member_batch:
        return None, 0
    lamps = [item for item in room["devices"] if item["product_type"] == 3]
    if not 2 <= len(lamps) <= 13 or len({row["label"] for row in lamps}) != len(lamps):
        return None, 0
    names = [row.get("display_name", row["label"]) for row in lamps]
    idx = bind_one(raw, names)
    if idx is None or lamps[idx].get("online") is not True:
        return None, 0
    if type(lamps[idx].get("state", {}).get("power")) is not bool:
        return None, 0
    action = "turn_" + vote.split("/")[1]
    if opening_members is not None and action == "turn_on" and lamps[idx]["state"]["power"] is False:
        member_batch = opening_members
    answers, cost = member_batch(raw, names)
    wanted = [action if i == idx else "preserve" for i in range(len(names))]
    if list(answers) != wanted:
        return None, cost
    return {"target": lamps[idx]["label"], "action": action, "inference_ms": cost}, cost


def review_excluded_lamp(raw, room, vote, choose, options, *, verify_single=None):
    """Cross-check a learned exclusion against the existing whole-room group scorer.

    A scope head may route a request to group review. Only the independent
    proposal supplies the action and members. A separately confirmed singleton
    can be checked by the original selector. Never repair a partial proposal.
    """
    if vote not in ("rest/on", "rest/off") or options.get("panel_purpose") != "operate":
        return None
    if not (options.get("include_groups") and options.get("use_member_direction")
            and options.get("member_batch") and options.get("direction_pair")):
        return None
    lamps = [item for item in room["devices"] if item["product_type"] == 3]
    if not 3 <= len(lamps) <= 13:
        return None

    from home_group_shadow import incomplete_series
    from home_room_selection import select_power_group

    names = [item.get("display_name", item["label"]) for item in lamps]
    excluded = bind_one(raw, names)
    if excluded is None:
        return None
    labels = [item["label"] for item in lamps]
    if len(set(labels)) != len(labels):
        raise ValueError("Ambiguous lamp labels")
    if any(item.get("online") is not True or type(item.get("state", {}).get("power")) is not bool
           for item in lamps):
        return {"target": "clarify", "action": "clarify", "inference_ms": 0}
    proposal = select_power_group(
        raw, room, choose, review_all_lamps=True, member_batch=options["member_batch"],
        use_member_direction=True, direction_pair=options["direction_pair"],
        channel_review=options.get("channel_review"),
        check_named_member=labels[excluded] if verify_single is not None else None,
    )
    members = proposal.get("members") or []
    cost = proposal["inference_ms"]
    action = "turn_" + vote.split("/")[1]
    if proposal.get("target") == "group" and proposal.get("action") == action:
        if (len(members) == len(labels) - 1 and set(members) == set(labels) - {labels[excluded]}
                and not incomplete_series(raw, {"全部灯具": lamps}, members)):
            return proposal
        # "Only this lamp; leave the others alone" can confuse the scope head.
        # Require the full two-list check above AND a matching original single
        # proposal. A group-of-one is never converted into a single instruction.
        if verify_single is not None and members == [labels[excluded]]:
            prior = verify_single()
            cost += prior["inference_ms"]
            if (prior.get("target") == labels[excluded] and prior.get("action") == action
                    and not any(k in prior for k in ("members", "group", "room_contact"))):
                return {**prior, "inference_ms": cost}
    return {"target": "clarify", "action": "clarify", "inference_ms": cost}


def compare_with_fallback(raw, room, purpose, vote, member_batch, original, *, opening_members=None):
    """Lab-only join. Check the roster even when a disputed turn uses the old selector."""
    from home_group_shadow import incomplete_series

    preferred, cost = compare_named_candidate(raw, room, purpose, vote, member_batch,
                                              opening_members=opening_members)
    if preferred is not None:
        return preferred
    prior = original()
    total = prior["inference_ms"] + cost
    if (prior.get("target") == "group" and prior["action"] in ("turn_on", "turn_off")):
        lamps = [row for row in room["devices"] if row["product_type"] == 3]
        if incomplete_series(raw, {"全部灯具": lamps}, prior["members"]):
            return {"action": "clarify", "target": "clarify", "inference_ms": total}
    return {**prior, "inference_ms": total}
