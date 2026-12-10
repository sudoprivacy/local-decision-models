"""Frozen synthetic room requests. A single fixture supplies the current state."""

# Each group starts with two immediate requests, then a question and a deferred request.
CASES = (
    ("色温灯2", "dim", "请把办公室壁灯的亮度调到45%", "刚才问了方法，现在把壁灯调暗到45%",
     "你能解释一下把壁灯调暗到45%需要几步吗", "壁灯降到45%这件事先放一放"),
    ("色温灯2", "brighten", "请把办公室壁灯的亮度调到70%", "这就把壁灯亮度升到70%吧",
     "如果让壁灯亮到70%，会改变色温吗", "开会前再把壁灯亮度升到70%，先保持"),
    ("窗帘1", "position", "请把办公室窗帘调到5%", "现在让办公室窗帘停到5%的位置",
     "我想知道窗帘怎么才能停在5%，教一下", "先别把帘子移到5%，我还在看说明"),
    ("窗帘1", "position", "把办公室窗帘调到0%", "请将窗帘位置设到0%，现在就走",
     "新同事问‘窗帘位置设到0%’什么意思", "过一会我再决定窗帘要不要设到0%"),
    ("色温灯2", "warmer", "把办公室壁灯的色温调整为3000K", "麻烦将壁灯的色温降低到3000K",
     "壁灯调到3000K是不是会更暖", "我还没决定要不要把壁灯的色温降到3000K"),
    ("开关面板1", "close_contact", "现在闭合办公室开关面板1第1路触点", "请把开关面板1的第1路闭合",
     "请说明开关面板1第1路触点闭合是什么意思", "先维持现状，面板1第1路暂缓闭合"),
    ("双路继电器1", "open_contact", "现在断开办公室双路继电器1第2路触点", "把双路继电器1第2路触点断开，谢谢",
     "我应该怎么断开双路继电器1第2路", "等我说可以，再断开双路继电器1第2路"),
    ("开关面板1", "backlight_off", "请关闭办公室开关面板1的背光", "把开关面板1本身的背光关掉吧",
     "有什么办法只关开关面板1的背光", "不是现在关面板1背光，等我发话"),
)


def examples():
    for target, action, command, paraphrase, tutorial, deferred in CASES:
        for kind, text in (("command", command), ("paraphrase", paraphrase),
                           ("tutorial", tutorial), ("deferred", deferred)):
            yield kind, text, target, action
