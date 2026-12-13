"""Score an employee's full single-lamp power and Kelvin request before state differencing."""


def questions(text, lamp, peers, kelvins):
    if not isinstance(text, str) or not text.strip() or not lamp or lamp in peers:
        raise ValueError("A raw request and distinct registered lamp are required")
    if not 0 < len(kelvins) <= 7 or len(set(kelvins)) != len(kelvins) or any(
        type(k) is not int or k <= 0 for k in kelvins
    ):
        raise ValueError("Expected one to seven distinct registered Kelvin settings")
    context = {"员工原话": text, "本题灯具": lamp, "房间其他设备": list(peers),
               "本题可设的色温K": list(kelvins)}
    power = {"on": "现在执行本灯请求，要求电源开", "off": "现在执行本灯请求，要求电源关",
             "same": "现在仅处理本灯，电源保持原样",
             "defer": "当前不用执行，属于提问、转述、将来、取消或纯状态描述",
             "outside": "整句还需要其他对象、参数、条件或动作，本题不能完整办理"}
    temperature = {"same": "没有要求一个新的绝对色温，保留现值",
                   **{k: f"最终目标 {k} K" for k in kelvins},
                   "outside": "所需色温不在选项中，或需要相对调节"}
    return [(context, "此题只可立即办理本灯的电源和绝对色温。考虑原话的全部要求，应该做什么？", power),
            (context, "只提取本题灯具现在要执行的绝对色温目标。询问、引述、条件和将来的数值不采用。", temperature)]


def plan(power, kelvin):
    if power in ("defer", "outside") or kelvin == "outside":
        return None
    result = {}
    if power in ("on", "off"):
        result["power"] = power == "on"
    elif power != "same":
        raise ValueError("Unrecognized power decision")
    if type(kelvin) is int:
        result["color_temperature_kelvin"] = kelvin
    elif kelvin != "same":
        raise ValueError("Unrecognized Kelvin decision")
    return result


def score(scorer, text, lamp, peers, kelvins, adapter="default"):
    primary = questions(text, lamp, peers, kelvins)
    alternate = [(state, question, dict(reversed(options.items()))) for state, question, options in primary]
    votes, elapsed = scorer.option_votes(primary + alternate, adapter)
    power, kelvin, reverse_power, reverse_kelvin = votes
    return plan(power, kelvin), plan(reverse_power, reverse_kelvin), elapsed


def select_immediate_lamp_goals(scorer, text, room, catalog):
    """Select the addressed lamp and the complete literal goal in one batch after the purpose vote."""
    from home_room_kelvin import kelvin_mentions

    amounts = kelvin_mentions(text)
    if len(amounts) != 1 or amounts[0][1] is None:
        return None, 0
    literal, goal = amounts[0]
    names = [d.get("display_name") or d["label"] for d in room["devices"]]
    eligible = {}
    for row, name in zip(room["devices"], names, strict=True):
        if row["product_type"] != 3 or row["online"] is not True or names.count(name) != 1:
            continue
        available = catalog.get(row["label"], ())
        before = row["state"].get("color_temperature_kelvin")
        if ((available == "device_range" or goal in available) and type(before) is int
                and 2700 <= before <= 6500 and type(row["state"].get("power")) is bool):
            eligible[row["label"]] = row
    if not 1 <= len(eligible) <= 14:
        return None, 0
    scope = {label: row.get("display_name") or label for label, row in eligible.items()}
    scope[None] = "没有唯一的一盏目标灯，或还要求操作别的设备"
    state = {"员工原话": text, "房间设备": names, "原话中的色温读数": literal}
    actions = {"both": f"现在只办两件事：使这一盏灯亮着，且最终色温为 {goal} K",
               "temperature": "只改色温，保持电源；或者只提到了灯现在的开关状态",
               "power": "只切换电源，数字是背景或当前读数",
               "other": "还要做别的动作，或涉及其他设备、先决条件、数值变化量或特定升降方向",
               "none": "没有立即执行这两项的明确要求"}
    first = (state, "员工现在要操作哪一盏灯？考虑整句是否能归到一盏灯。", scope)
    second = (state, "要完整满足原话，立刻执行哪个方案？", actions)
    pairs = [first, second, (state, first[1], dict(reversed(scope.items()))),
             (state, second[1], dict(reversed(actions.items())))]
    votes, cost = scorer.option_votes(pairs, "default")
    label, action, reversed_label, reversed_action = votes
    if label not in eligible or label != reversed_label or action != "both" or reversed_action != action:
        return None, cost
    row = eligible[label]
    before = row["state"]["color_temperature_kelvin"]
    direction = "keep" if before == goal else "warmer" if goal < before else "cooler"
    result = {"target": label, "action": direction, "same_lamp_open": True,
              "room_kelvin": {"before": before, "goal": goal, "literal": literal}}
    if row["state"]["power"] is False:
        result["room_power_confirmation"] = {"target": label, "before": False, "action": "turn_on"}
    return result, cost


def review_open_kelvin(scorer, text, room, prior, registered_kelvins, adapter="default", *,
                       review_named_clarification=False):
    """Review the original room-selected target and return an optional typed amendment plus its cost."""
    from home_room_kelvin import kelvin_mentions

    if (not room.get("observed_at") or prior.get("observed_at") != room["observed_at"]
            or prior.get("mode") != "advice" or prior.get("executed") is not False
            or prior.get("model") != "home-decision-9b"
            or (prior.get("action") not in ("keep", "warmer", "cooler")
                and not (review_named_clarification and prior.get("action") == "clarify"))
            or any(k in prior for k in ("room_kelvin", "room_brightness", "room_backlight", "room_contact",
                                        "room_power_confirmation", "same_lamp_open", "curtain_position", "steps",
                                        "power_confirmation_required", "request_purpose"))):
        return None, 0
    rows = [row for row in room["devices"] if row["label"] == prior.get("target")]
    if len(rows) != 1:
        return None, 0
    row = rows[0]
    if row.get("product_type") != 3 or row.get("online") is not True or not row.get("display_name"):
        return None, 0
    before = row["state"].get("color_temperature_kelvin")
    power = row["state"].get("power")
    if type(power) is not bool or type(before) is not int or not 2700 <= before <= 6500:
        return None, 0
    name = row["display_name"]
    peers = [d.get("display_name") or d["label"] for d in room["devices"] if d is not row]
    # A signed absolute Kelvin request requires one admissible numeric span. The
    # first room model has already processed the entire message, including queries.
    amounts = kelvin_mentions(text)
    if name in peers or len(amounts) != 1 or amounts[0][1] is None:
        return None, 0
    requested = amounts[0][1]
    if registered_kelvins == "device_range":
        # The gateway accepts the full integral Kelvin range. Keep the original
        # literal, the observation and both boundaries as distinct model options.
        registered_kelvins = sorted({2700, before, requested, 6500})
    elif not registered_kelvins or requested not in registered_kelvins:
        return None, 0
    elif len(registered_kelvins) > 7:
        nearby = sorted(registered_kelvins, key=lambda k: (abs(requested - k), k))
        priority = [requested] + ([before] if before in registered_kelvins else []) + nearby
        registered_kelvins = sorted(list(dict.fromkeys(priority))[:7])
    forward, reverse, elapsed = score(scorer, text, name, peers, registered_kelvins, adapter)
    if (not isinstance(forward, dict) or forward != reverse or set(forward) != {"power", "color_temperature_kelvin"}
            or forward["power"] is not True):
        return None, elapsed
    goal = forward["color_temperature_kelvin"]
    if amounts[0][1] != goal:
        return None, elapsed
    action = "keep" if before == goal else "warmer" if goal < before else "cooler"
    if prior["action"] not in (action, "clarify"):
        return None, elapsed
    result = dict(prior, action=action, room_kelvin={"before": before, "goal": goal, "literal": amounts[0][0]},
                  same_lamp_open=True)
    if power is False:
        result["room_power_confirmation"] = {"target": row["label"], "before": False, "action": "turn_on"}
    return result, elapsed
