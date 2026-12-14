"""Score an absolute brightness goal and a distinct lamp's power goal from one employee turn."""

from itertools import permutations


def specifications(text, room):
    lamps = {d["label"]: d.get("display_name") or d["label"]
             for d in room["devices"] if d["product_type"] == 3 and d.get("online") is True}
    mentions = room.get("brightness_request", {}).get("amounts", [])
    amounts = {m["value"]: f"最终亮度 {m['value']}%" for m in mentions
               if type(m.get("value")) is int and 1 <= m["value"] <= 100}
    if len(set(lamps.values())) != len(lamps) or not 2 <= len(lamps) <= 4 or not amounts:
        return {}
    state = {"员工原话": text, "可用灯具名称": list(lamps.values())}
    scope = {
        "pair": "现在将一盏灯设到指定的绝对亮度，同时打开或关闭另一盏灯；这样就完整满足了请求",
        "one": "只要求一项变更，或两项要求指向同一盏灯",
        "other": "还有其他设备或动作，或者要求的是相对变化、范围不明",
        "passive": "询问、引用、记录、设为以后操作或暂不执行",
    }
    targets = {**lamps, None: "没有或无法唯一确定"}
    pairs = {(a, b): f"{lamps[a]}调亮度，{lamps[b]}切换电源" for a, b in permutations(lamps, 2)}
    pairs[None] = "原话没有要求立即对两盏不同的灯分别做这两项，或含其他要求"
    return {
        "scope": (state, "通读整句话，应当如何处理？", scope),
        "level_lamp": (state, "员工指定了哪一盏灯的最终亮度？", targets),
        "power_lamp": (state, "除了调亮度，还明确要开关哪一盏灯的电源？", targets),
        "pair": (state, "请选择完整对应原话的组合，留意两盏灯分别做什么。", pairs),
        "power": (state, "被要求单独切换电源的灯最终应处于什么状态？",
                  {"on": "开灯、点亮", "off": "关灯、熄灭", None: "没有要求或不明确"}),
        "value": (state, "哪一项是员工要设定的最终绝对亮度？",
                  {**amounts, None: "只是现状或相对增减，没有明确指定最终值"}),
    }


def assemble(votes, method):
    if votes.get("scope") != "pair" or votes.get("power") not in ("on", "off") or votes.get("value") is None:
        return None
    separate = (votes.get("level_lamp"), votes.get("power_lamp"))
    together = votes.get("pair")
    if method == "joint":
        pair = together
    elif method == "separate":
        pair = separate
    elif method == "agreement":
        pair = separate if separate == together else None
    else:
        raise ValueError("Unknown target selection")
    if not pair or None in pair or pair[0] == pair[1]:
        return None
    return {pair[0]: {"brightness_percent": votes["value"]}, pair[1]: {"power": votes["power"] == "on"}}


def probe(scorer, text, room):
    parts = specifications(text, room)
    if not parts:
        return {}, 0
    rows = list(parts.values())
    reverse = [(s, q, dict(reversed(opts.items()))) for s, q, opts in rows]
    winners, elapsed = scorer.option_votes(rows + reverse, "default")
    answers = list(winners)
    n = len(rows)
    return {name: dict(zip(parts, values, strict=True)) for name, values in
            (("forward", answers[:n]), ("reverse", answers[n:]))}, elapsed
