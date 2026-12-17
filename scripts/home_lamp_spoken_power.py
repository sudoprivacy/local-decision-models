"""Synthetic utterances to separate lamp power from unrelated requests to turn something off."""

from home_lamp_ambient_cases import Trial

# The first 20 forms are the original comparison. Keep their ordering stable for paired reports.
FORMS = (
    ("turn_off", (
        "帮忙把{}给关了吧", "帮忙把{}关了吧", "把{}给关了吧", "把{}关了吧",
        "关了{}吧", "{}给关一下", "麻烦关下{}呗", "关闭{}",
    )),
    ("turn_on", ("帮忙把{}给开了吧", "把{}开了吧", "把{}打开一下", "打开{}")),
    (None, ("帮忙把{}给关了吧，先不要执行", "帮忙把{}给关了吧，这句话什么意思", "怎么把{}给关了呀")),
    ("dim", ("帮忙把{}给关小一点",)),
    (None, ("明天把{}给关了吧", "别把{}给关了啊", "{}是不是给关了", "给{}设置个关灯提醒")),
    ("turn_off", (
        "那个{}给关了呗", "能不能把{}给关了呀", "帮忙把{}给关掉吧",
        "麻烦把{}给熄掉吧", "把{}给关一下好嘛", "{}就给我关了吧",
    )),
    (None, (
        "把{}的提示音给关了吧", "帮忙把{}的渐变模式给关了吧", "把{}的定时开灯给关了吧",
        "给{}关下音乐吧", "请把{}的联动给关了吧", "把{}的童锁给关了吧", "把{}的自动亮度给关了吧",
        "把{}的蓝牙给关了吧", "把{}给关了吧，等等我没说完", "别把{}给关了吧",
    )),
)


def trials(bindings):
    """Use ephemeral (target, name) pairs, never persist site-specific aliases here."""
    rows = tuple(bindings)
    if not rows or any(not isinstance(x, str) or not x.strip() for row in rows for x in row):
        raise ValueError("expected named lamps")
    for column in zip(*rows, strict=True):
        if len(set(column)) != len(rows):
            raise ValueError("ambiguous lamp reference")
    for action, templates in FORMS:
        for template in templates:
            for target, name in rows:
                yield Trial("power" if action in {"turn_on", "turn_off"} else "control",
                            template.format(name), action != "turn_on", action, (target,) if action else ())


def outcome(trial, answer):
    """An unwanted write is a separate failure from an incomplete answer or refusal."""
    if (answer.get("mode") != "advice" or answer.get("executed") is not False
            or not isinstance(answer.get("action"), str)):
        raise ValueError("expected an unexecuted decision")
    if trial.kind == "power" and trial.matches(answer):
        return "correct_power"
    action = answer["action"]
    if action in {"turn_on", "turn_off"}:
        return "wrong_power" if trial.kind == "power" else "unwanted_power"
    if action in {"clarify", "hold", "keep", "unsupported", "read", "help_request", "future_rule", "text_request"}:
        return "missed_power" if trial.kind == "power" else "no_immediate_action"
    if action == "dim" and trial.action == "dim" and trial.matches(answer):
        return "dim_request"
    return "inspect_other_action"
