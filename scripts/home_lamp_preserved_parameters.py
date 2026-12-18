"""Paired object examples with an explicit clause preserving a different setting."""

from home_spoken_pause_probe import _identity

TRAIN_NAMES = ("门廊灯带8", "书柜射灯", "吧台吊灯", "廊桥阅读灯", "休息室顶灯", "车库壁灯", "中岛吊灯", "榻榻米灯")
TEST_NAMES = ("窗台灯", "一楼灯带3", "花房筒灯", "餐边柜壁灯")
TRAIN_KEEP = ("色调", "亮度", "预设", "定时", "白光比例", "灯光模式", "冷暖", "照明强度")
TEST_KEEP = ("颜色", "色温", "灯效", "日程")
TRAIN_FEATURES = ("断电提示", "提醒音", "声控开关", "联动选项", "夜间辅助", "电量指示", "自动感应", "呼吸效果")
TEST_FEATURES = ("温度告警", "柔光选项", "状态小灯", "开机提示")


def variants(held):
    names, params, features = ((TEST_NAMES, TEST_KEEP, TEST_FEATURES) if held else
                               (TRAIN_NAMES, TRAIN_KEEP, TRAIN_FEATURES))
    templates = (
        "{param}保持原样就好，能帮我{long}{obj}吗",
        "不用管{param}，{obj}你帮忙{verb}了吧",
        "我不想动{param}，麻烦把{obj}先{verb}一下",
        "先{long}{obj}就行，{param}还用刚才的",
    ) if held else (
        "{param}不必调整，直接把{obj}{verb}了",
        "别去调{param}，帮忙{long}{obj}吧",
        "{param}照旧，请把{obj}给{verb}了好吗",
        "把{obj}{verb}下就行，{param}留着别动",
        "先别碰{param}，{obj}给我{verb}一下",
        "请{long}{obj}，不要调整{param}",
    )
    for i, name in enumerate(names):
        for verb, long in (("开", "打开"), ("关", "关闭")):
            for j, template in enumerate(templates):
                param, feature = params[(i + j) % len(params)], features[(i + 3 * j) % len(features)]
                for label, obj in (("power", name), ("feature", name + "的" + feature)):
                    yield label, template.format(param=param, obj=obj, verb=verb, long=long), name


def split(reserved):
    seen = {_identity(text) for text in reserved}
    train, held = list(variants(False)), list(variants(True))
    for _, text, name in train + held:
        if text.count(name) != 1 or _identity(text) in seen:
            raise ValueError("Missing name or overlapping power contrast")
        seen.add(_identity(text))
    return train, held


TRAIN_INDICATORS = ("提示灯", "定位灯", "联网指示灯", "状态灯")
TEST_INDICATORS = ("按键灯", "配网指示灯")


def light_pairs(held):
    names, indicators = ((TEST_NAMES, TEST_INDICATORS) if held else (TRAIN_NAMES, TRAIN_INDICATORS))
    patterns = (
        "{obj}马上给我{verb}一下嘛", "劳驾{verb}一下{obj}", "麻烦把{obj}先{verb}吧",
    ) if held else (
        "帮我{verb}{obj}", "{obj}麻烦{verb}下", "请把{obj}给{verb}", "{obj}这会儿先{verb}吧",
    )
    for i, name in enumerate(names):
        for verb in ("点亮", "熄灭"):
            for j, pattern in enumerate(patterns):
                feature = indicators[(i + j) % len(indicators)]
                for label, obj in (("power", name), ("feature", name + "的" + feature)):
                    yield label, pattern.format(verb=verb, obj=obj), name


def light_split(reserved):
    train, test = tuple(light_pairs(False)), tuple(light_pairs(True))
    seen = {_identity(text) for text in reserved}
    for _, text, name in train + test:
        signature = _identity(text)
        if text.count(name) != 1 or signature in seen:
            raise ValueError("Invalid light pair")
        seen.add(signature)
    return train, test
