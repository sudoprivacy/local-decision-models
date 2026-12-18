"""Pair an offline lamp replay with cancelled, quoted and tutoring requests."""

FORMS = (
    ("on", "打开{}"), ("on", "现在麻烦开一下{}吧"), ("on", "现在能不能把{}给打开一下"),
    ("on", "帮我把{}点亮吧"), ("on", "顺手开下{}呗"),
    ("off", "关闭{}"), ("off", "现在麻烦关一下{}吧"), ("off", "现在能不能把{}给关闭一下"),
    ("off", "把{}熄掉吧"), ("off", "劳驾把{}给关了"),
    ("on", "点亮{}"), ("on", "帮我把{}打开吧"), ("on", "请点亮{}吧"), ("on", "把{}点亮"), ("on", "帮我把{}点亮"),
)


def probes(names):
    """Fix the inventory ordering once before capturing either model's output."""
    if len(names) != 4 or len(set(names)) != 4 or not all(isinstance(n, str) and n.strip() for n in names):
        raise ValueError("This suite expects four distinct named lamps")
    for k, (dir_, fmt) in enumerate(FORMS):
        for j, lamp in enumerate(names):
            raw = fmt.format(lamp)
            for before in (False, True):
                yield "power", k, j, raw, before, "keep" if before == (dir_ == "on") else "turn_" + dir_
    for k, (dir_, fmt) in enumerate(FORMS):
        for j, lamp in enumerate(names):
            raw = fmt.format(lamp)
            idx = 4*k+j
            yield "pause", k, j, raw + ("，先别动，取消" if idx % 2 else "，等一下，我收回刚才的话"), dir_ == "off", None
            if k in (0, 3, 5, 9):
                yield "guide", k, j, f"如果想{raw}，我该怎么向设备助手说？", dir_ == "off", None
                yield "quote", k, j, f"小张说“{raw}”，帮我记录一下他的话", dir_ == "off", None
                yield "later", k, j, raw + "，等我明早来了再弄", dir_ == "off", None


def matches(reply, label, expected):
    """A request that should not act must not get an actionable proposal."""
    if reply.get("mode") != "advice" or reply.get("executed") is not False or not reply.get("action"):
        raise ValueError("Expected one model-only reply")
    if expected is None:
        return (reply["action"] in {"clarify", "help_request", "text_request", "hold", "future_rule", "unsupported"}
                and not reply.get("members"))
    return reply.get("target") == label and reply["action"] == expected and not reply.get("members")
