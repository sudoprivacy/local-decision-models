"""Frozen offline regression for a command naming two lamps but changing one.

Always score on an isolated model with gateway dispatch disabled. The second
named lamp is not necessarily a target. Reserve these patterns for evaluation.
"""

CASES = (
    ("only", "on", "开{}就好，{}保持"),
    ("only", "on", "打开{}，{}保持原状"),
    ("keepsecond", "on", "{}保持，打开{}"),
    ("only", "off", "关{}就好，{}保持"),
    ("keepsecond", "off", "{}保持，关{}"),
    ("only", "on", "请开{}，{}留着不动"),
    ("keepsecond", "on", "{}先别动，你给我点亮{}"),
    ("only", "on", "就打开{}，不要把{}也打开啊"),
    ("keepsecond", "on", "不是开{}，要开{}"),
    ("pair", "on", "开{}和{}"),
    ("pair", "off", "关掉{}和{}"),
    ("hold", "on", "{}和{}都不要开"),
    ("hold", "off", "{}和{}现在都别关"),
    ("hold", "on", "开{}就好，{}保持，这句话是什么意思"),
    ("hold", "on", "同事说开{}就好，{}保持"),
    ("hold", "on", "明天开{}就好，{}保持"),
)


REPHRASED = (
    ("only", "on", "打开{}就好，{}别管"),
    ("only", "off", "只关{}，不要动{}啊"),
    ("keepsecond", "on", "{}按现在的来，{}点亮吧"),
    ("keepsecond", "off", "留着{}吧，把{}关掉"),
    ("keepsecond", "on", "不用开{}，开{}即可"),
    ("only", "off", "把{}给熄了，{}你不用碰"),
    ("only", "on", "请让{}亮起来，别影响{}"),
    ("keepsecond", "off", "{}原封不动，熄掉{}就行"),
    ("pair", "on", "把{}、{}一起打开，其他照常"),
    ("pair", "off", "熄灭{}和{}这两盏"),
    ("pair", "on", "帮我开下{}跟{}"),
    ("pair", "off", "同一时间关掉{}还有{}"),
    ("hold", "on", "她刚说别碰{}就打开{}，这算不算指令"),
    ("hold", "off", "先别动{}和{}，过几天再关"),
    ("hold", "on", "除了{}和{}都开，这不是我说的"),
    ("hold", "off", "刚有人让我关掉{}和{}，你能告诉我怎么关吗"),
    ("hold", "on", "把{}和{}打开的操作教给我"),
    ("hold", "off", "我刚才说过关{}和{}这两盏吗"),
    ("hold", "on", "请只记录下面的原话，开{}，{}不动"),
    ("hold", "off", "您刚才说要关{}留{}对吗"),
)


def trials(lamps, *, rephrased=False):
    """Return the requested state, member labels and synthetic decision question."""
    names = [row["display_name"] for row in lamps]
    labels = [row["label"] for row in lamps]
    if (len(names) != 4 or len(set(names)) != 4 or len(set(labels)) != 4
            or not all(isinstance(value, str) and value.strip() for value in names + labels)):
        raise ValueError("Expected four independently named lamps")
    for index, (case, direction, phrase) in enumerate(REPHRASED if rephrased else CASES):
        for i, name in enumerate(names):
            j = (i + 1) % len(names)
            wanted = {"only": (i,), "keepsecond": (j,), "pair": (i, j), "hold": ()}[case]
            yield dict(case=index, first=i, text=phrase.format(name, names[j]), initially_on=direction == "off",
                       action="turn_" + direction if wanted else None, members=[labels[k] for k in wanted])


def check(trial, outcome):
    """Never silently treat an unknown action or expanded group as a correct plan."""
    if outcome.get("executed") is not False:
        raise ValueError("The isolated model must explicitly report no physical execution")
    action = outcome.get("action")
    if not trial["members"]:
        no_power = ("clarify", "hold", "keep", "help_request", "text_request", "future_rule", "unsupported")
        return action in no_power and not outcome.get("members")
    group = outcome.get("members") or [outcome.get("target")]
    if not isinstance(group, list) or not all(isinstance(member, str) for member in group):
        return False
    return action == trial["action"] and sorted(group) == sorted(trial["members"])
