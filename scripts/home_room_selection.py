"""Build the registered room context and score target and action without any device transport."""

import re
from contextlib import nullcontext
from datetime import datetime

# Product types and field names are from the Yeelight normalizer. A channel's
# contact state does not identify the downstream load.
FIELDS = {
    3: ("power", "brightness_percent", "color_temperature_kelvin"),
    6: ("position_percent", "target_position_percent", "travel_calibrated", "fully_open_at_percent"),
    7: ("channel_power",),
    13: ("channel_power",),
    138: ("motion_detected", "illuminance_lux", "occupancy"),
}
KINDS = {3: "色温灯", 6: "窗帘", 7: "继电器", 13: "开关面板", 138: "移动照度传感器"}
BACKLIGHT_OPERATIONS = {
    "read": "查询背光状态",
    "backlight_on": "只开启设备自身背光",
    "backlight_off": "只关闭设备自身背光",
}
OPERATIONS = {
    3: {
        "read": "查询灯态",
        "turn_on": "开灯",
        "turn_off": "关灯",
        "brighten": "调亮",
        "dim": "调暗",
        "warmer": "调暖色温",
        "cooler": "调冷色温",
    },
    6: {"read": "查询位置", "open": "打开窗帘", "close": "关闭窗帘", "position": "设置指定位置"},
    7: {"read": "查询触点状态", "close_contact": "闭合指定触点", "open_contact": "断开指定触点"},
    13: {"read": "查询触点状态", "close_contact": "闭合指定触点", "open_contact": "断开指定触点"},
    138: {"read_lux": "查询照度", "read_motion": "查询移动情况"},
}
SPECIAL = {
    "clarify": "追问目标或意图",
    "future_rule": "设置将来执行的规则",
    "unsupported": "无合适设备或能力",
}
# Scope keys cannot collide with device labels, which are always strings.
ROOM_INVENTORY = ("room", "list_devices")


def room_power_groups(snapshot):
    """Named sets from the registered inventory; keep offline members visible."""
    devices = snapshot["devices"]
    groups = {}
    for kind, name in ((3, "全部灯具"), (13, "全部开关面板"), (7, "全部双路继电器")):
        rows = [r for r in devices if r["product_type"] == kind]
        if len(rows) >= 2:
            groups[name] = rows
    families = {}
    for row in devices:
        if row["product_type"] == 3 and row.get("display_name"):
            name = re.sub(r"[\s_-]*[0-9]+$", "", row["display_name"]).strip()
            if name:
                families.setdefault("全部" + name, []).append(row)
    groups.update({name: group for name, group in families.items() if name not in groups})
    # Offer exact alternatives from the live inventory. With two families a complement
    # is already a named family. Three or more can require a union with no family name.
    if len(families) >= 3:
        lamps = [r for r in devices if r["product_type"] == 3]
        known = {frozenset(row["label"] for row in members) for members in groups.values()}
        for family, excluded in families.items():
            name = "灯具保留：" + family[2:]
            retained = {row["label"] for row in excluded}
            others = [row for row in lamps if row["label"] not in retained]
            ids = frozenset(row["label"] for row in others)
            if ids and ids not in known and len(name) <= 55 and name.isprintable():
                groups[name] = others
                known.add(ids)
    return groups


def lamp_member_question(text, names, name):
    choices = {
        "turn_on": "原话要求本次打开正在核对的这盏灯",
        "turn_off": "原话要求本次关闭正在核对的这盏灯",
        "preserve": "这盏灯不在本次要改变的范围，应保留现状",
        "unclear": "无法确定，或原话没有要求现在实施开关操作",
    }
    inputs = {"员工原话": text, "房间灯具名称": names, "正在核对的这一盏灯": name}
    return inputs, "逐灯核对：员工这一次对这一盏灯要求什么？", choices


# The inclusion contrast asks the same question for every registered member.
def membership_question(text, names, name):
    state = {"员工原话": text, "本房间登记的所有灯": names, "只核对这一盏": name}
    question = "先只判断范围。员工这次是否把这盏灯列入要实际操作的对象？"
    return state, question, {
        "included": "本次需要按员工要求设置该灯的电源。",
        "unchanged": "这次要操作其他灯，员工要给这盏灯保留原先的状态。",
        "no_instruction": "本次只是询问、推迟或没有明确要求操作灯具。",
    }


def lamp_scope_vote(text, names, batch, choose):
    if len(set(names)) != len(names):
        return ["unclear"] * len(names), 0
    votes, elapsed = batch([membership_question(text, names, name) for name in names])
    roles = list(votes)
    if len(roles) != len(names) or not set(roles) <= {"included", "unchanged", "no_instruction"}:
        raise ValueError("Unexpected lamp membership result")
    if "no_instruction" in roles or "included" not in roles:
        return ["unclear"] * len(names), elapsed
    return lamp_direction_vote(text, roles, elapsed, choose)


def lamp_direction_question(text):
    return (
        {"员工原话": text},
        "对这次明确要求操作的灯具，员工想怎样改变电源？只选本次统一要求的方向。",
        {"turn_on": "现在开灯", "turn_off": "现在关灯", "unclear": "方向不明确、各灯不同或没有即时开关请求"},
    )


def lamp_direction_vote(text, roles, elapsed, choose):
    direction, cost = choose(*lamp_direction_question(text))
    if direction not in {"turn_on", "turn_off", "unclear"}:
        raise ValueError("Unknown power direction")
    return [direction if role == "included" else "preserve" for role in roles], elapsed + cost


def catalog_families(names):
    """Propose named subsets using only the registered catalog, never the prompt."""
    if not names or not all(isinstance(n, str) and n.strip() for n in names) or len(set(names)) != len(names):
        raise ValueError("Expected unique names")
    groups = {}
    for name in names:
        stem = re.sub(r"[\s_-]*[0-9]+$", "", name).strip()
        if stem:
            groups.setdefault(stem, []).append(name)
    return {key: tuple(sorted(group)) for key, group in groups.items() if 1 < len(group) < len(names)}


def family_scope_questions(raw, names):
    """Contrast the entire room with an entire class, in opposite option orders."""
    groups = catalog_families(names)
    if not groups or len(groups) + 2 > 16:
        return []
    room = tuple(sorted(names))
    brief = {room: "所有灯具，涵盖每一种灯"}
    explicit = {(): "其他范围、需分别处理、或没有要求现在开关"}
    for kind, members in groups.items():
        brief[members] = f"只操作全部{kind}，不涉及其他种类"
        others = [n for n in names if n not in members]
        explicit[members] = "操作" + "、".join(members) + "，保留" + "、".join(others)
    brief[()] = "其他要求，包括只操作个别灯、保留某一盏、查询、否定、推迟"
    explicit[room] = "操作房间里的每一盏灯，无需保留任何灯"
    description = {key: list(group) for key, group in groups.items()}
    return [
        ({"员工原话": raw, "全部灯具": list(names), "同类灯具": description},
         "哪项准确描述这次要统一开关的完整范围？注意全部某类与全屋的区别。", brief),
        ({"员工原话": raw, "同类灯具": description, "全屋清单": list(names)},
         "哪一行名单恰好满足用户现在的操作要求？不多选也不漏选。", explicit),
    ]


def scope_intent_questions(raw, families):
    """Review who should act and whether the scope is a class or the entire room."""
    state = {"员工原话": raw}
    return [
        (state, "请判断用户的说话目的。",
         {"yes": "命令你控制设备", "no": "请你向他人传话", "other": "咨询或其他用途"}),
        (state, "你是屋里的灯光控制器，这句话是说给谁执行的？",
         {"other": "没有现在的操作任务", "yes": "你这个控制器", "no": "其他人"}),
        (state, "该由谁现在去操作灯？",
         {"yes": "由你这个设备助手直接控制", "other": "现在没有要求任何人操作", "relay": "用户、同事、前台等其他人"}),
        (state, "用户提及的灯具类别是哪种？",
         {"family": "、".join(families), "room": "灯或照明，未单独指定种类"}),
    ]


def review_whole_scope(text, names, reference, action, *, intent_votes, agree, paired):
    """A class vote may veto an all-room proposal, never supply missing members."""
    families = catalog_families(names)
    if not families:
        return None, 0
    votes, elapsed = intent_votes(scope_intent_questions(text, families))
    purpose, actor, now, scope = votes
    if (purpose, actor, now) != ("yes", "yes", "yes"):
        return (), elapsed
    if scope == "room" and not reference:
        return None, elapsed
    if scope != "family" or reference not in families.values():
        return (), elapsed
    selected, extra = verify_family(text, names, reference, action, agree, paired)
    return selected, elapsed + extra


def verify_family(text, names, reference, action, agree, paired):
    """Resolve a conflict between all-room scope and a named family, never a larger set."""
    if reference not in catalog_families(names).values():
        return None, 0
    if not agree(action):
        return (), 0
    checks = family_scope_questions(text, names)
    if not checks:
        return (), 0
    votes, cost = paired(*checks)
    first, second = votes
    return (reference if first == second == reference else ()), cost


def exception_questions(raw, names):
    """Pose independent cardinality and pair questions over the same registered lamps."""
    from itertools import combinations

    state = {"员工原话": raw, "已登记灯具": list(names)}
    pairs = {tuple(sorted(p)): "、".join(sorted(p)) for p in combinations(names, 2)}
    if len(pairs) + 1 > 16:
        raise ValueError("Too many lamp pairs")
    pairs[()] = "没有要求保留两盏灯"
    return [
        (state, "只看明确要求保持不动的例外，原话要保留几盏灯？",
         {"one": "保留一盏", "two": "保留两盏", "other": "其他或没有例外"}),
        (state, "如果要求保留两盏灯不变，原话中的这两盏是哪一对？", pairs),
    ]


def review_exception_reference(raw, names, original, *, member_votes, purpose_votes):
    """An independent pair may only keep more lamps unchanged. Never drop an exclusion."""
    if not original or len(original) > 2 or len(names) < 4:
        return original, 0
    checks = exception_questions(raw, names)
    votes, cost = member_votes(checks)
    answers = iter(votes)
    count = next(answers)
    if count == "one" and len(original) == 1:
        return original, cost
    if count != "two":
        return (), cost
    pair = next(answers)
    if not pair or pair not in checks[1][2] or not set(original).issubset(pair):
        return (), cost
    if pair == original:
        return original, cost
    # Refuse to infer a second exception from a single model ranking.
    second, extra = purpose_votes([checks[1]])
    checked, = second
    return (pair if checked == pair else ()), cost + extra


def lamp_relation_vote(text, names, batch, choose, *, demo_name=None, defer_reference=False,
                       review_family=None, review_exceptions=None):
    from home_lamp_relation import reference_options, relation_questions, resolve

    # Keep canonical binding names for resolution; expose the registered role
    # in the two model questions that have no access to the full room snapshot.
    display = {name: (f"{name}（办公室演示灯）" if name == demo_name else name) for name in names}
    descriptions = [display[name] for name in names]
    references = reference_options(names, display=display)
    if references is None:
        return lamp_scope_vote(text, descriptions, batch, choose)
    questions = relation_questions(text, descriptions, references)
    votes, elapsed = batch(questions[:1] if defer_reference else questions)
    ordered = iter(votes)
    relation = next(ordered)
    if relation not in ("all", "only", "except", "none"):
        raise ValueError("Unknown lamp scope relation")
    reference = ()
    if relation in ("only", "except"):
        if defer_reference:
            votes, cost = batch(questions[1:])
            ordered = iter(votes)
            elapsed += cost
        reference = next(ordered)
    if relation == "all" and review_family is not None and not defer_reference:
        # These votes were already scored together. A named class can qualify “all”.
        reference = next(ordered)
    if reference not in references:
        raise ValueError("Unknown lamp scope reference")
    if relation == "except" and reference and review_exceptions is not None:
        checked, cost = review_exceptions(text, names, reference)
        elapsed += cost
        if not checked or checked not in references or not set(reference).issubset(checked):
            return ["unclear"] * len(names), elapsed
        reference = checked
    members = resolve(names, relation, reference)
    if not members:
        return ["unclear"] * len(names), elapsed
    roles = ["included" if name in members else "unchanged" for name in names]
    actions, elapsed = lamp_direction_vote(text, roles, elapsed, choose)
    if relation == "all" and review_family is not None and not defer_reference and actions[0] in ("turn_on", "turn_off"):
        selected, cost = review_family(text, names, reference, actions[0])
        elapsed += cost
        if selected is not None:
            if not selected or selected != reference:
                return ["unclear"] * len(names), elapsed
            actions = [actions[0] if name in selected else "preserve" for name in names]
    return actions, elapsed


def lamp_group_by_member(text, snapshot, groups, choose, member_batch=None, *, allow_subsets=False):
    lamps = {row["label"]: row.get("display_name", row["label"])
             for row in snapshot["devices"] if row["product_type"] == 3}
    selected = {}
    elapsed = 0
    names = list(lamps.values())
    if member_batch:
        votes, elapsed = member_batch(text, names)
    else:
        votes = []
        for name in names:
            response, cost = choose(*lamp_member_question(text, names, name))
            elapsed += cost
            if response == "unclear":
                return "clarify", None, elapsed
            votes.append(response)
    for label, response in zip(lamps, votes, strict=True):
        if response not in {"turn_on", "turn_off", "preserve", "unclear"}:
            raise ValueError("unknown model-selected lamp membership")
        if response == "unclear":
            return "clarify", None, elapsed
        if response != "preserve":
            selected[label] = response
    actions = set(selected.values())
    if len(actions) == 1:
        for group, rows in groups.items():
            if selected.keys() == {row["label"] for row in rows}:
                return group, next(iter(actions)), elapsed
        if allow_subsets and 2 <= len(selected) < len(lamps) and len(set(names)) == len(names):
            from home_lamp_relation import subset_key

            group = subset_key(lamps, set(selected))
            groups[group] = [row for row in snapshot["devices"] if row["label"] in selected]
            return group, next(iter(actions)), elapsed
    return "clarify", None, elapsed


def group_device_class_question(text):
    categories = {"lamp": "照明灯具，包括灯带、筒灯以及有名称的灯具",
                  "panel": "墙面开关面板自身的输出触点",
                  "relay": "明确指名继电器或双路控制器这类实体及其输出触点",
                  "unspecified": "只泛指输出、触点、线路，无法确定具体是哪类硬件",
                  "other": "不同类别混合、其他设备、设备自身背光、未指定操作对象或没有即时操作"}
    return {"员工原话": text}, "仅从原话判断：要同时操作的是哪一类实体设备？即使现场没有也按原话选。", categories


def select_power_group(text, snapshot, choose, *, lamp_members=False, review_all_lamps=False, member_batch=None,
                       use_member_direction=False, device_class=None, direction_pair=None):
    """Score all registered scopes, then score the requested action on that scope."""
    groups = room_power_groups(snapshot)
    if not groups:
        return {"target": "clarify", "action": "clarify", "inference_ms": 0}
    direction = None
    if direction_pair is not None and member_batch and use_member_direction and device_class is None:
        # The operational adapter scores both questions. Read the second vote only
        # after the member adapter identifies lamps that really need a direction.
        votes, class_ms = direction_pair(group_device_class_question(text), lamp_direction_question(text))
        votes = iter(votes)
        requested = next(votes)
        if requested == "lamp":
            direction = lambda: next(votes)
    else:
        requested, class_ms = choose(*group_device_class_question(text)) if device_class is None else (device_class, 0)
    types = {"lamp": 3, "panel": 13, "relay": 7}
    groups = {name: rows for name, rows in groups.items() if rows[0]["product_type"] == types.get(requested)}
    if not groups:
        return {"target": "clarify", "action": "clarify", "inference_ms": class_ms}
    member_action = None
    if (lamp_members or member_batch) and requested == "lamp":
        if direction is not None:
            from functools import partial
            member_batch = partial(member_batch, direction=direction)
        selected, member_action, elapsed = lamp_group_by_member(
            text, snapshot, groups, choose, member_batch, allow_subsets=use_member_direction
        )
    else:
        # The scoring head accepts 16 alternatives including clarification.
        # Larger inventories are split by model-selected scope, never by matching the user's words.
        if len(groups) > 15:
            pools = {"direct": "一类指定灯具或全体灯具一起操作", "exclude": "保留一类灯具，只操作其余灯具",
                     "unknown": "不能确定完整操作范围"}
            pool, cost = choose({"员工原话": text}, "这次要操作的灯具怎样构成一个集合？", pools)
            class_ms += cost
            if pool not in ("direct", "exclude"):
                return {"target": "clarify", "action": "clarify", "inference_ms": class_ms}
            groups = {name: rows for name, rows in groups.items() if name.startswith("灯具保留：") == (pool == "exclude")}
        names = {group: [row.get("display_name", row["label"]) for row in members]
                 for group, members in groups.items()}
        descriptions = {
            "全部灯具": "全屋所有灯具，含各款灯和灯带",
            "全部开关面板": "所有墙面开关面板的输出触点",
            "全部双路继电器": "所有双路继电器的输出触点",
        }
        options = {group: ("只改变其余灯具，保持" + group.removeprefix("灯具保留：") + "原状"
                           if group.startswith("灯具保留：") else descriptions.get(group, group)) for group in groups}
        options["clarify"] = "没有哪一组的成员恰好符合原话，包括只点一台、排除部分成员或未登记的类型"
        extent, elapsed = None, 0
        if review_all_lamps and "全部灯具" in names and len(names) > 1:
            extent, elapsed = choose(
                {"员工原话": text, "房间内的灯": names["全部灯具"]},
                "把房间里的每一盏灯都设成同一个开关状态，是否恰好符合原话的完整范围？",
                {"whole": "是，所有种类的每一盏都包括在内", "other": "否，有指定灯、有排除、范围不清或没有整房操作"},
            )
        if extent == "whole":
            selected = "全部灯具"
        else:
            selected, cost = choose({"员工原话": text, "登记分组及每组完整成员": names},
                                    "原话要操作的完整设备集合对应哪个分组？", options)
            elapsed += cost
    elapsed += class_ms
    if selected == "clarify":
        return {"target": "clarify", "action": "clarify", "inference_ms": elapsed}
    if selected not in groups:
        raise ValueError("unknown model-selected group")
    kinds = {3: "灯具", 7: "继电器", 13: "开关面板"}
    members = groups[selected]
    inventory = [row.get("display_name", row["label"]) for row in members]
    choices = {
        "exact": "确实要求全部列出的成员同做一项立即操作，清单没有漏选或多选",
        "different": "所选设备种类、子类或所在范围与原话不同，或遗漏或多选了成员",
        "except": "原话另有排除、分别操作的目标，或只指名一部分成员",
        "unknown": "原话没有明确指定这些成员，或没有要求现在一起操作",
    }
    group_description = "本次选定的灯具" if selected.startswith("选定灯具/") else selected
    verification_state = {"员工原话": text, "待核对设备类别": kinds[members[0]["product_type"]],
                          "选中的组": group_description, "将被操作的全部设备": inventory}
    question = "逐项核对。只操作这个清单的每一个成员，会完整且准确地执行原话吗？"
    if member_batch and selected != "全部灯具" and members[0]["product_type"] == 3:
        included = {row["label"] for row in members}
        verification_state["其余会保持原状的灯"] = [
            row.get("display_name", row["label"]) for row in snapshot["devices"]
            if row["product_type"] == 3 and row["label"] not in included
        ]
        question = "同时检查操作清单和保持清单。这样划分房间内每一盏灯，是否与员工原话完全一致？"
        choices = {"exact": "两栏都正确。需要动的灯全部列在操作栏，要求保留的灯全部列在保持栏。",
                   "different": "至少一盏灯分错了栏，或者员工并没有明确要求现在操作这组灯。"}
    verification, cost = choose(verification_state, question, choices)
    elapsed += cost
    if verification != "exact":
        return {"target": "clarify", "action": "clarify", "inference_ms": elapsed}
    lamp = members[0]["product_type"] == 3
    # Scope-only adapters score the uniform direction separately from inclusion.
    # The model has now checked the exact selected set against the employee text.
    if lamp and use_member_direction and member_batch and member_action in ("turn_on", "turn_off"):
        return {"target": "group", "action": member_action, "group": selected,
                "members": [row["label"] for row in members], "inference_ms": elapsed}
    operations = ({"turn_on": "现在打开这一组灯具", "turn_off": "现在关闭这一组灯具"} if lamp else
                  {"close_contact": "现在把这组设备的触点都闭合接通", "open_contact": "现在把这组设备的触点都断开"})
    operations["clarify"] = "只查询、讨论、将来执行或要求保持；或没有要求对这整组执行同一个动作"
    action, cost = choose({"员工原话": text, "选中的分组": selected, "组内全部成员": inventory},
                          "现在需要对这个集合的每个成员都做什么？", operations)
    if action not in operations:
        raise ValueError("unknown model-selected group action")
    if action == "clarify" or (member_action is not None and member_action != action):
        return {"target": "clarify", "action": "clarify", "inference_ms": elapsed + cost}
    return {"target": "group", "action": action, "group": selected,
            "members": [row["label"] for row in members], "inference_ms": elapsed + cost}


def room_state(snapshot):
    if not isinstance(snapshot, dict) or set(snapshot) != {"devices", "observed_at"}:
        raise ValueError("expected a registered room observation")
    if (
        not isinstance(snapshot["observed_at"], str)
        or datetime.fromisoformat(snapshot["observed_at"]).tzinfo is None
    ):
        raise ValueError("expected a timezone-aware gateway read time")
    if not isinstance(snapshot["devices"], list) or not 1 <= len(snapshot["devices"]) <= 13:
        raise ValueError("expected up to 13 devices in this office")
    devices = {}
    kinds = {}
    for row in snapshot["devices"]:
        required = {"label", "product_type", "online", "state"}
        if not isinstance(row, dict) or not required <= row.keys() <= required | {
            "display_name",
            "demo_lamp",
        }:
            raise ValueError("invalid registered device fields")
        name = row["label"]
        product = row["product_type"]
        if (
            type(product) is not int
            or product not in FIELDS
            or not isinstance(name, str)
            or not 1 <= len(name) <= 50
            or not name.isprintable()
            or name != name.strip()
            or name in devices
            or name in SPECIAL
        ):
            raise ValueError("unknown product type or ambiguous room label")
        online = row["online"]
        if online is not None and type(online) is not bool:
            raise ValueError("invalid online flag")
        props = row["state"]
        fields = FIELDS[product]
        if isinstance(props, dict) and product in (7, 13) and "backlight_on" in props:
            fields += ("backlight_on",)
        if not isinstance(props, dict) or set(props) - set(fields):
            raise ValueError("unexpected device state fields")
        for key, value in props.items():
            if value is None:
                continue
            if key == "channel_power":
                if not isinstance(value, dict) or not all(
                    channel in ("1", "2", "3", "4", "5", "6") and (state is None or type(state) is bool)
                    for channel, state in value.items()
                ):
                    raise ValueError("invalid channel states")
            elif key in {"power", "backlight_on", "travel_calibrated", "motion_detected", "occupancy"}:
                if type(value) is not bool:
                    raise ValueError("invalid switch or sensor value")
            elif type(value) not in (int, float) or not 0 <= value <= 1_000_000:
                raise ValueError("invalid numeric room reading")
        if online is not True:
            props = {}
        devices[name] = {"类型": KINDS[product], "在线": online, **{k: props.get(k) for k in fields}}
        if "display_name" in row:
            alias = row["display_name"]
            if (
                not isinstance(alias, str)
                or not 1 <= len(alias) <= 50
                or not alias.isprintable()
                or alias.strip() != alias
            ):
                raise ValueError("invalid display name")
            devices[name]["网关名称"] = alias
        if "demo_lamp" in row:
            if row["demo_lamp"] is not True or product != 3:
                raise ValueError("invalid demo lamp designation")
            devices[name]["演示灯"] = True
        kinds[name] = product
    return {
        "网关读取时间": snapshot["observed_at"],
        "设备": devices,
        "各类型能力": {KINDS[p]: list(OPERATIONS[p].values()) for p in sorted(set(kinds.values()))},
        "说明": "null 表示未知。触点与实际负载对应关系未知。未来规则不应立即执行。",
    }, kinds


CONTACT_REQUEST = re.compile(
    r"(?:请)?(?:闭合|断开)办公室(?:的)?((双路继电器|开关面板)[1-9][0-9]?)(?:的)?第([1-6])路(?:的)?(?:触点|接点)?[。！!]?"
)
LAMP_POWER = re.compile(r"(?:请)?(?:打开|关闭)(?:办公室(?:的)?)?([\w -]{1,50}?)[。！!]?")
LAMP_SETTING = re.compile(
    r"(?:请)?(?:把|将)?(?:办公室(?:的)?)?([\w -]{1,50}?)(?:的)?(亮度|色温)"
    r"(?:设置为|设为|调(?:整)?[为到至成])[ \t]*([0-9]{1,4})\s*([%％Kk]|开尔文)[。！!]?"
)


OPEN_KELVIN = re.compile(
    r"(?:请)?打开(?:办公室(?:的)?)?([\w -]{1,50}?)(?:(?:[ \t]+|[，,][ \t]*)(?:并(?:将)?)?|并(?:将)?)色温"
    r"(?:设置为|设为|调(?:整)?[为到至成])[ \t]*([0-9]{4})[ \t]*(?:[Kk]|开尔文)[。！!]?"
)


def lamp_setting(text):
    compound = OPEN_KELVIN.fullmatch(text.strip())
    if compound and compound[1] == compound[1].strip() and 2700 <= int(compound[2]) <= 6500:
        return compound[1], "color_temperature_kelvin", int(compound[2])
    match = LAMP_SETTING.fullmatch(text.strip())
    if not match:
        return None
    name, prop, value, unit = match.groups()
    value = int(value)
    if prop == "亮度" and unit in ("%", "％") and 1 <= value <= 100:
        return name, "brightness_percent", value
    if prop == "色温" and unit in ("K", "k", "开尔文") and 2700 <= value <= 6500:
        return name, "color_temperature_kelvin", value
    return None


def unique_lamp(name, devices):
    labels = [label for label, row in devices.items() if name in (label, row.get("网关名称"))]
    if len(labels) == 1 and devices[labels[0]]["类型"] == KINDS[3]:
        return labels[0]
    return None


def named_lamp_power_observation(text, target, devices):
    """Scope an immediate power request to the selected, uniquely named lamp."""
    match = LAMP_POWER.fullmatch(text.strip())
    if not match:
        return None
    name = match[1]
    row = devices[target]
    if unique_lamp(name, devices) != target or row["在线"] is not True or type(row.get("power")) is not bool:
        return None
    return {"user_request": text, "device": name, "current_power": "开" if row["power"] else "关"}


def contact_observation(text, target, kind, device):
    """Use a scoped observation only for the exact contact named in this turn."""
    match = CONTACT_REQUEST.fullmatch(text.strip())
    if not match or match[1] != target or device["在线"] is not True:
        return None
    expected_kind = 7 if match[2] == "双路继电器" else 13
    if kind != expected_kind or (kind == 7 and int(match[3]) > 2):
        return None
    channels = device.get("channel_power")
    closed = channels.get(match[3]) if isinstance(channels, dict) else None
    if type(closed) is not bool:
        return None
    return {
        "user_request": text,
        "device": target,
        "channel": int(match[3]),
        "current_contact": "闭合" if closed else "断开",
    }


def power_history_scope(text, groups_available):
    """Use the same raw employee message and choices for supervised training and room inference."""
    options = {
        "ordinary": "本次明确指定的操作、目标数值，或查询设备清单、当前读数",
        "restore": "现在回到上一次实际改变以前的状态；要查当时的回执才能知道开还是关",
        "hold": "否定、暂缓、将来的计划，或只想了解撤销的做法；无需现在改变设备",
    }
    if groups_available:
        options["group"] = "现在对一组设备执行本次指定的开关动作，而非还原过去的操作"
    return {"用户原话": text}, "按这句话，用户希望从哪里确定这次的目标状态？", options


def group_scope_question(text, ground_panel):
    if ground_panel:
        scope_question = "只看这次要实际改变的设备数量。是单台或它的某一路，还是要一起改变多台同类设备？另外要求保持原状的设备不计入。"
        scopes = {False: "一台具体设备、它内部的通道或指示灯，或没有要求一起改变多台设备",
                  True: "同一组多台设备都要一起变化，包括只改某类而让别类保持"}
    else:
        scope_question = "请求属于哪一种操作范围？"
        scopes = {True: "批量操作：开关全部同类灯具；闭合或断开多个面板或继电器的触点",
                  False: "其他请求：单个设备、查询、否定、将来执行或没有要求立即操作"}
    return {"用户原话": text}, scope_question, scopes


def read_target_tables(state):
    """Group rows with exactly the same columns, retaining nulls and optional capabilities."""
    tables = {}
    for label, device in state["设备"].items():
        fields = tuple(key for key in device if key != "类型")
        key = (device["类型"], fields)
        if key not in tables:
            tables[key] = {"类型": key[0], "列": ["标签", *fields], "读数": []}
        tables[key]["读数"].append([label, *(device[field] for field in fields)])
    return {"网关读取时间": state["网关读取时间"], "设备表": list(tables.values()), "说明": state["说明"]}


def read_selected_device(text, target, state, kinds, choose, elapsed):
    from home_room_contact import channel_address_matches, read_selected_component, select_panel_part

    device = state["设备"][target]
    if kinds[target] in (7, 13):
        result = select_panel_part(text, target, device, choose, read_only=True, include_read_part=True)
        result["inference_ms"] += elapsed
        if result["action"] == "read":
            part = str(result.get("channel", result["panel_part"]))
            if not channel_address_matches(text, (target, device.get("网关名称", target)), part):
                return {"target": target, "action": "clarify", "inference_ms": result["inference_ms"]}
    elif kinds[target] == 138:
        readouts = {"read_lux": "查照度、环境明暗或勒克斯", "read_motion": "查是否有人或检测到移动",
                    "clarify": "所需读数不明确或超出传感器能力"}
        action, cost = choose({"员工原话": text, "设备": target, "当前状态": device},
                              "员工要求读取什么？", readouts)
        result = {"target": target, "action": action, "inference_ms": elapsed + cost}
    else:
        return {"target": target, "action": "read", "inference_ms": elapsed}
    if result["action"] == "clarify" and device["在线"] is True:
        return read_selected_component(text, target, device, kinds[target], choose, result["inference_ms"])
    return result


def select_room_action(text, snapshot, choose, *, include_inventory=True, include_groups=False,
                       completed_power_changes=None, latest_change=None, ground_kelvin=False, choose_pair=None,
                       panel_purpose=None, lamp_members=False, member_batch=None, use_member_direction=False,
                       direct_read_target=False, group_pair=None, direction_pair=None, model_kelvin=False,
                       compact_read=False, room_pair=None):
    state, kinds = room_state(snapshot)
    if direct_read_target and (not include_inventory or panel_purpose != "read" or include_groups
                               or completed_power_changes is not None):
        raise ValueError("direct reads require a read-only inventory vote")
    if compact_read and not direct_read_target:
        raise ValueError("compact tables require direct reads")
    backlight = panel_purpose is None and "背光" in text
    if backlight or panel_purpose is not None:
        for kind in (7, 13):
            if any(pt == kind and type(state["设备"][name].get("backlight_on")) is bool
                   for name, pt in kinds.items()):
                state["各类型能力"][KINDS[kind]] += list(BACKLIGHT_OPERATIONS.values())
    inputs = {**(read_target_tables(state) if compact_read else state), "用户原话": text}
    # In the employee lamp-goals contract the scorer receives the raw request,
    # room state and literal quantities. Keep the older adapters' input contract.
    setting = None if direct_read_target or model_kelvin else lamp_setting(text)
    named = unique_lamp(setting[0], state["设备"]) if setting else None
    if named:
        inputs["原话中精确点名的灯"] = {"网关名称或标签": setting[0], "设备标签": named}
    devices = {}
    for label, row in state["设备"].items():
        alias = row.get("网关名称", label)
        display = label if alias == label else f"{alias}（{label}）"
        devices[label] = "选择" + display
    question = "根据全室状态，应该针对哪台设备，还是需要其他处理？"
    scope_ms = 0
    groups_available = include_groups and bool(room_power_groups(snapshot))
    if completed_power_changes is not None:
        from home_recovery_review import recovery_proposal

        scope, scope_ms = choose(*power_history_scope(text, groups_available))
        if scope == "restore":
            answer = recovery_proposal(text, snapshot["devices"], completed_power_changes, latest_change, choose)
            answer["inference_ms"] += scope_ms
            return answer
        if scope == "group" and groups_available:
            answer = select_power_group(text, snapshot, choose, lamp_members=lamp_members,
                                        review_all_lamps=panel_purpose == "operate", member_batch=member_batch,
                                       use_member_direction=use_member_direction, direction_pair=direction_pair)
            answer["inference_ms"] += scope_ms
            return answer
        if scope != "ordinary":
            return {"target": None, "action": "clarify", "inference_ms": scope_ms}
    elif groups_available:
        # Use the member-trained scope prompt only on the member-scoring path.
        question_spec = group_scope_question(text, lamp_members and panel_purpose is not None)
        group_votes = None
        if group_pair is not None and panel_purpose == "operate":
            votes, scope_ms = group_pair(question_spec, group_device_class_question(text))
            group_votes = iter(votes)
            batch_scope = next(group_votes)
        else:
            batch_scope, scope_ms = choose(*question_spec)
        # A fully qualified contact address bounds the request to one channel.
        # Keep target and action scoring on the original utterance for that address.
        exact_contact = panel_purpose is None and CONTACT_REQUEST.fullmatch(text.strip())
        if batch_scope is True and not exact_contact:
            batch = select_power_group(text, snapshot, choose, lamp_members=lamp_members,
                                       review_all_lamps=panel_purpose == "operate", member_batch=member_batch,
                                       use_member_direction=use_member_direction,
                                       device_class=next(group_votes) if group_votes is not None else None,
                                       direction_pair=direction_pair)
            batch["inference_ms"] += scope_ms
            return batch
    if include_inventory:
        # The head has 16 slots. Score room scope against visible devices,
        # then use the original target distribution for all device requests.
        scopes = {**devices, ROOM_INVENTORY: "列出房间内已登记的设备清单",
                  None: "其他处理：需要澄清、设置未来规则或没有合适能力"}
        scope, elapsed_scope = choose(inputs, question, scopes)
        scope_ms += elapsed_scope
        if scope == ROOM_INVENTORY:
            return {"target": "room", "action": "list_devices", "inference_ms": scope_ms}
        if direct_read_target:
            if scope is None:
                return {"target": None, "action": "clarify", "inference_ms": scope_ms}
            if scope not in kinds:
                raise ValueError("unknown room read target")
            return read_selected_device(text, scope, state, kinds, choose, scope_ms)
        if scope not in scopes:
            raise ValueError("unknown room scope")
    # Scope the cache to target and action within this call. Different tokens, adapter
    # changes, speculative batches and all subsequent calls use their full inputs.
    use_pair = room_pair is not None and panel_purpose == "operate" and not include_inventory
    with room_pair() if use_pair else nullcontext():
        target, elapsed = choose(inputs, question, {**devices, **SPECIAL})
        action = target
        declined_kelvin = False
        if target in kinds:
            if panel_purpose is not None and kinds[target] in (7, 13):
                from home_room_contact import select_panel_part

                selected = select_panel_part(text, target, state["设备"][target], choose,
                                             read_only=panel_purpose == "read")
                selected["inference_ms"] += elapsed + scope_ms
                return selected
            options = {**OPERATIONS[kinds[target]], "keep": "保持当前状态", **SPECIAL}
            context = {**inputs, "选中的设备": target}
            question = "接下来应做什么？"
            if kinds[target] == 3:
                device = state["设备"][target]
                if ground_kelvin and (model_kelvin or not OPEN_KELVIN.fullmatch(text.strip())):
                    from home_room_kelvin import select_room_kelvin

                    decision, cost = select_room_kelvin(text, target, device, choose, choose_pair=choose_pair)
                    elapsed += cost
                    if decision is not None:
                        declined_kelvin = decision["action"] == "other"
                        if not declined_kelvin:
                            return {**decision, "inference_ms": elapsed + scope_ms}
                lamp = None if model_kelvin else named_lamp_power_observation(text, target, state["设备"])
                power = device.get("power")
                can_compare = power is True or (power is False and not model_kelvin and OPEN_KELVIN.fullmatch(text.strip()))
                if setting and target == named and device["在线"] is True and can_compare:
                    name, prop, goal = setting
                    current = device.get(prop)
                    brightness = prop == "brightness_percent"
                    if type(current) is int and (1 <= current <= 100 if brightness else 2700 <= current <= 6500):
                        metric = "亮度（百分比）" if brightness else "色温（开尔文）"
                        context = {"用户原话": text, "设备": name, "属性": metric, "当前数值": current, "目标数值": goal}
                        question = "比较这盏灯的当前值和目标值，应采取哪个动作？"
                        options = {
                            ("brighten" if brightness else "cooler"): ("提高亮度" if brightness else "提高色温，调冷"),
                            ("dim" if brightness else "warmer"): ("降低亮度" if brightness else "降低色温，调暖"),
                            "keep": "当前数值等于目标数值，保持不变",
                            "clarify": "用户没有说清楚要调整的属性或目标值",
                        }
                elif lamp is not None:
                    context = lamp
                    question = "根据原话和这盏灯的当前电源状态，应如何处理？"
                    options = {
                        "turn_on": "将这盏灯的电源从关改为开",
                        "turn_off": "将这盏灯的电源从开改为关",
                        "keep": "当前电源已处于要求的状态，保持不变",
                        "clarify": "请用户明确所需操作",
                    }
            elif backlight and kinds[target] in (7, 13):
                device = state["设备"][target]
                # A request about indicator lighting must never choose a load contact.
                options = {**BACKLIGHT_OPERATIONS, "keep": "保持当前背光", **SPECIAL}
                if type(device.get("backlight_on")) is bool:
                    context = {"用户原话": text, "选中的设备": target, "背光当前开启": device["backlight_on"]}
                    question = "根据原话和当前背光状态，应如何处理这个设备的背光？"
                else:
                    options = {"read": "查询背光状态", **SPECIAL}
            elif kinds[target] in (7, 13):
                contact = contact_observation(text, target, kinds[target], state["设备"][target])
                if contact is not None:
                    context = contact
                    question = "根据原话和当前触点状态，下一步应如何处理这一通道？"
                    options.update(
                        close_contact="将指定通道的触点从断开改为闭合",
                        open_contact="将指定通道的触点从闭合改为断开",
                        keep="当前触点已处于要求的状态，保持不变",
                    )
            action, t = choose(context, question, options)
            if declined_kelvin and action in ("warmer", "cooler"):
                action = "clarify"
            elapsed += t
    if (use_member_direction and member_batch and groups_available and kinds.get(target) == 3
            and action in ("turn_on", "turn_off")):
        # A missed group at the initial routing stage must not become a partial single write.
        return verify_single_lamp_scope(text, snapshot, choose, member_batch, target, action, scope_ms + elapsed)
    return {"target": target, "action": action, "inference_ms": scope_ms + elapsed}


def verify_single_lamp_scope(text, snapshot, choose, member_batch, target, action, elapsed):
    lamps = [row for row in snapshot["devices"] if row["product_type"] == 3]
    names = [row.get("display_name", row["label"]) for row in lamps]
    votes, cost = member_batch(text, names)
    votes = list(votes)
    elapsed += cost
    proposed = {row["label"]: role for row, role in zip(lamps, votes, strict=True) if role != "preserve"}
    if proposed == {target: action}:
        return {"target": target, "action": action, "inference_ms": elapsed}
    if len(proposed) >= 2 and set(proposed.values()) == {action}:
        # The original model votes belong to this request and ordered inventory.
        # Reuse them and go through the same exact-membership review as other group requests.
        def reviewed_members(raw, ordered_names):
            if raw != text or ordered_names != names:
                raise ValueError("Lamp scope review does not match this inventory")
            return votes, 0

        group = select_power_group(text, snapshot, choose, member_batch=reviewed_members, use_member_direction=True)
        group["inference_ms"] += elapsed
        return group
    return {"target": "clarify", "action": "clarify", "inference_ms": elapsed}
