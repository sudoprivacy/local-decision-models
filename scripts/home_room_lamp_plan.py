"""Shadow scoring for complete multi-lamp requests. Returns goals without dispatching them."""

from itertools import product

from home_room_brightness import validate_brightness_request
from home_room_kelvin import kelvin_mentions


def property_options(kelvin, brightness):
    options = {}
    for power, temperature, level in product(
        (None, True, False), (None, kelvin) if kelvin is not None else (None,),
        (None, brightness) if brightness is not None else (None,),
    ):
        if power is False and (temperature is not None or level is not None):
            continue
        parts = []
        if power is not None:
            parts.append("打开电源" if power else "关闭电源")
        if temperature is not None:
            parts.append(f"将色温设为 {temperature} K")
        if level is not None:
            parts.append(f"将亮度设为 {level}%")
        options[(power, temperature, level)] = "并".join(parts) or "员工没有要求改变这盏灯，保持各项现状"
    options["unsupported"] = "这盏灯的要求不明确或所需操作不在方案中"
    return options


def score_lamp_plan(scorer, text, room):
    lamps = [r for r in room["devices"] if r["product_type"] == 3]
    names = [r.get("display_name") or r["label"] for r in lamps]
    labels = [r["label"] for r in lamps]
    kelvins = kelvin_mentions(text)
    brightness = validate_brightness_request(room["brightness_request"], text)["amounts"]
    if (not lamps or len(set(names)) != len(names) or len(set(labels)) != len(labels)
            or len(kelvins) != 1 or kelvins[0][1] is None or len(brightness) > 1
            or (brightness and brightness[0]["value"] is None)):
        return None, 0
    degree = kelvins[0][1]
    level = brightness[0]["value"] if brightness else None
    scope = {"lamps": "现在执行，对象都能唯一确定，只需要本房间具名灯的电源、绝对色温或绝对亮度",
             "other": "还需要其他设备或其他种类的动作，或者无法确定具体是哪盏灯",
             "passive": "没有要求现在动设备，例如转述、说明、规则、查询或暂缓"}
    context = {"员工原话": text, "可用灯具": names}
    rows = [(context, "读完整句，员工希望现在办理什么？", scope)]
    supported = room["lamp_kelvin_choices"]
    for lamp, name in zip(lamps, names, strict=True):
        choices = supported.get(lamp["label"], [])
        permitted = choices == "device_range" or degree in choices
        state = {**context, "当前要判断的灯": name, "该灯现状": lamp["state"]}
        options = property_options(degree if permitted else None, level)
        rows.append((state, "逐盏分配原话中的动作。这一盏被要求做哪些事？属于其他灯的动作不要选。", options))
    reverse = [(state, q, dict(reversed(opts.items()))) for state, q, opts in rows]
    votes, elapsed = scorer.option_votes(rows + reverse, "default")
    votes = list(votes)
    if len(votes) != 2 * len(rows):
        raise ValueError("Incomplete room votes")
    if votes[:len(rows)] != votes[len(rows):] or votes[0] != "lamps":
        return None, elapsed
    result = {}
    for lamp, choice in zip(lamps, votes[1:len(rows)], strict=True):
        if choice == "unsupported":
            return None, elapsed
        power, temperature, brightness = choice
        fields = {k: v for k, v in zip(("power", "color_temperature_kelvin", "brightness_percent"),
                                       (power, temperature, brightness), strict=True) if v is not None}
        if fields:
            if lamp["online"] is not True:
                return None, elapsed
            result[lamp["label"]] = fields
    return result or None, elapsed
