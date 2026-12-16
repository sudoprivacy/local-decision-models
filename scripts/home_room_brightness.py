"""Ground a model-selected lamp brightness action in its fresh reading and the employee's quantity."""

MODES = {
    "up_default": "在当前亮度上提高家庭约定的一小步，未指定变化量",
    "down_default": "在当前亮度上降低家庭约定的一小步，未指定变化量",
    "up_by": "这次按员工说的明确数值增加这么多百分点",
    "down_by": "这次按员工说的明确数值减少这么多百分点",
    "set": "将最终亮度设成话语指定的那个百分比",
    "none": "本轮没有要求立刻改变这盏灯的亮度",
}


def validate_brightness_request(request, text):
    if (not isinstance(request, dict) or request.keys() != {"step_pp", "amounts"}
            or type(request["step_pp"]) is not int or not 1 <= request["step_pp"] <= 100
            or not isinstance(request["amounts"], list) or len(request["amounts"]) > len(text)):
        raise ValueError("invalid room brightness context")
    offset = 0
    for mention in request["amounts"]:
        if (not isinstance(mention, dict) or mention.keys() != {"literal", "value"}
                or not isinstance(mention["literal"], str) or not mention["literal"]
                or (mention["value"] is not None and
                    (type(mention["value"]) is not int or not 1 <= mention["value"] <= 100))):
            raise ValueError("invalid room brightness quantity")
        index = text.find(mention["literal"], offset)
        if index < 0:
            raise ValueError("room brightness quantity missing from employee text")
        offset = index + len(mention["literal"])
    return request


def power_on_questions(text):
    state = {"员工原话": text, "设备当前电源": "关"}
    question = "这句话现在是否要求改变灯的电源状态？"
    choices = {"power": "现在明确要求打开这盏灯的电源，把关闭状态改为点亮",
               "other": "本次只调亮度、提问、暂缓或谈及开灯，没有要求现在接通电源"}
    first = (state, question, choices)
    second = (state, question, dict(reversed(list(choices.items()))))
    return first, second


def task_question(text):
    return ({"员工原话": text}, "要求调节的是哪一类？", {
        "brightness": "明暗、亮度百分比", "tone": "光色冷暖、色温",
        "power": "打开或关闭灯具", "other": "不止一种，或无操作",
    })


def power_task_questions(text, name):
    return (({"员工原话": text, "选中灯具": name}, "请判断原话针对这一盏灯的电源操作。", {
        "turn_off": "关掉", "turn_on": "打开", "unclear": "不只操作这盏灯的电源或没有要求开关",
    }), task_question(text))


def tone_task_questions(text, name):
    return (({"员工原话": text, "选中灯具": name}, "员工现在需要怎样改变这盏灯的光色？", {
        "warmer": "调暖", "cooler": "调冷", "other": "没有要求调整色温，或者有其他任务",
    }), task_question(text))


class SingleLampReview:
    """Bundle the direction and optional power checks within one observed room request."""

    def __init__(self, raw, devices, batch):
        self.raw = raw
        self.lamps = [d for d in devices if d["product_type"] == 3]
        self.batch = batch
        self.pending = None

    def power(self, text, name):
        self.pending = None
        matches = [d for d in self.lamps if (d.get("display_name") or d["label"]) == name]
        if self.raw != text or len(matches) != 1 or matches[0]["online"] is not True:
            return "unclear", 0
        row = matches[0]
        before = row["state"].get("power")
        if type(before) is not bool:
            return "unclear", 0
        specs = power_task_questions(text, name)
        if not before:
            specs += power_on_questions(text)
        votes, cost = self.batch(specs)
        votes = iter(votes)
        action, scope = next(votes, None), next(votes, None)
        if scope != "power" or action not in ("turn_on", "turn_off"):
            return "unclear", cost
        if not before and action == "turn_on":
            self.pending = (row["label"], votes)
        return action, cost

    def power_pair(self, target):
        # Never substitute a precomputed answer for different options, even
        # if a dict equality comparison would ignore their order.
        def paired(first, second):
            pending, self.pending = self.pending, None
            if pending is not None and pending[0] == target:
                for supplied, original in zip((first, second), power_on_questions(self.raw), strict=True):
                    if supplied != original or list(supplied[2]) != list(original[2]):
                        raise ValueError("Power confirmation changed within the request")
                return pending[1], 0
            return self.batch((first, second))

        return paired

    def check_tone(self, plan):
        rows = [d for d in self.lamps if d["label"] == plan["target"]]
        if len(rows) != 1 or rows[0]["online"] is not True:
            return {"target": None, "action": "clarify", "inference_ms": plan["inference_ms"]}
        name = rows[0].get("display_name") or rows[0]["label"]
        answers, cost = self.batch(tone_task_questions(self.raw, name))
        elapsed = plan["inference_ms"] + cost
        if tuple(answers) != (plan["action"], "tone"):
            return {"target": None, "action": "clarify", "inference_ms": elapsed}
        return {**plan, "inference_ms": elapsed}


def confirm_power_on(plan, text, choose, choose_pair):
    first, second = power_on_questions(text)
    if choose_pair is not None:
        votes, elapsed = choose_pair(first, second)
        first_vote, second_vote = votes
        confirmed = first_vote == second_vote == "power"
    else:
        vote, elapsed = choose(*first)
        confirmed = vote == "power"
        if confirmed:
            vote, extra = choose(*second)
            confirmed = vote == "power"
            elapsed += extra
    result = {**plan, "inference_ms": plan["inference_ms"] + elapsed}
    if not confirmed:
        result.update(action="clarify", power_confirmation_required=True)
    return result


def brightness_questions(inputs):
    """Score the quantity and the scope independently, without suggesting a second target."""
    raw = {"员工原话": inputs["员工原话"]}
    target = {**raw, "选中灯具": inputs["选中灯具"]}
    return (
        (inputs, "员工是要把最终亮度设到某个值、改变多少、还是只改变默认的一步？", MODES),
        (raw, "原话有没有要求打开或关闭某个设备？", {"single": "没有", "other": "有"}),
        (raw, "这句话的要求分为几种？", {"single": "只调亮度", "other": "同时开关或其他要求"}),
        (target, "这次还要处理别的设备吗？", {"single": "不用，只调亮度", "other": "需要查询或操作别的设备"}),
    )


def ground_brightness(plan, text, room, request, choose, choose_pair=None, *, brightness_votes=None):
    action = plan["action"]
    if action not in ("turn_on", "brighten", "dim", "keep") or any(k in plan for k in ("room_kelvin", "room_backlight", "room_contact")):
        return plan
    row = next((r for r in room["devices"] if r["label"] == plan["target"] and r["product_type"] == 3), None)
    if row is None:
        return plan
    state = row["state"]
    if action == "turn_on":
        if row["online"] is True and state.get("power") is False:
            return confirm_power_on(plan, text, choose, choose_pair)
        return plan
    before = state.get("brightness_percent")
    if row["online"] is not True or state.get("power") is not True or type(before) is not int or not 1 <= before <= 100:
        return plan
    step = request["step_pp"]
    inputs = {"员工原话": text, "选中灯具": row.get("display_name") or row["label"],
              "网关当前亮度百分比": before, "家庭默认每小步百分点": step}
    elapsed = plan["inference_ms"]
    questions = brightness_questions(inputs)
    if brightness_votes is None:
        mode, cost = choose(*questions[0])
    else:
        # The remaining votes are speculative. Do not infer a second task
        # from them unless there is a valid brightness proposal to review.
        votes, cost = brightness_votes(questions)
        votes = iter(votes)
        mode = next(votes, None)
    elapsed += cost
    plan = {**plan, "inference_ms": elapsed}
    if mode == "none":
        return plan if action == "keep" else {**plan, "action": "clarify"}
    mentions = request["amounts"]
    rejected = {**plan, "action": "clarify"}
    if len(mentions) > 4 or any(m["value"] is None for m in mentions):
        return rejected
    literal = None
    if mode in ("up_default", "down_default"):
        if mentions:
            return rejected
        amount = step
    elif mode in ("up_by", "down_by", "set") and mentions:
        values = {m["value"]: m["literal"] for m in mentions}
        amount = next(iter(values))
        if len(values) > 1:
            options = {n: f"{n} 是本次所指的目标或变化量" for n in values}
            options[None] = "缺少唯一数值"
            amount, cost = choose(inputs, "忽略原有状态和被明确排除的数字，哪一个数是本次操作实际采用的量？", options)
            elapsed += cost
            if type(amount) is not int or amount not in values:
                return {**rejected, "inference_ms": elapsed}
        literal = values[amount]
    else:
        return rejected
    goal = (amount if mode == "set" else min(100, before + amount) if mode in ("up_default", "up_by")
            else max(1, before - amount))
    direction = "brighten" if goal > before else "dim" if goal < before else "keep"
    at_limit = goal == before and ((before == 100 and action == "brighten" and mode in ("up_default", "up_by"))
                                   or (before == 1 and action == "dim" and mode in ("down_default", "down_by")))
    if direction != action and not at_limit:
        return {**rejected, "inference_ms": elapsed}
    if brightness_votes is not None:
        checks = tuple(votes)
        if checks != ("single", "single", "single"):
            result = {"action": "clarify", "target": None, "inference_ms": elapsed}
            if len(checks) == 3 and "other" in checks and set(checks) <= {"single", "other"}:
                result["request_purpose"] = "mixed"
            return result
    return {**plan, "action": direction, "inference_ms": elapsed,
            "room_brightness": {"before": before, "goal": goal, "mode": mode, "amount": amount, "literal": literal}}
