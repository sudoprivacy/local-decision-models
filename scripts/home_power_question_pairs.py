"""Paired power requests for the original completeness check. Lab data only."""

from home_family_review_cases import normalized

TRAIN_LAMPS = ("纱帘灯1", "采光井灯2", "天幕主灯", "全部角灯", "藏书灯带2", "轨道吊灯",
               "沙发边上两盏灯", "工作间里的灯", "地台射灯1", "走道两侧照明")
HELD_LAMPS = ("帷幕灯2", "拐角小夜灯", "一对壁灯", "室内灯光")


def pairs(held):
    for name in HELD_LAMPS if held else TRAIN_LAMPS:
        for v, short in (("打开", "开"), ("关闭", "关")):
            if held:
                yield f"劳驾，你能把{name}{v}下么", f"劳驾，你能告诉我如何把{name}{v}么"
                yield f"这会能不能帮忙{v}{name}呀", f"她想知道这会能不能帮忙{v}{name}"
                yield f"{name}能先给我{short}一下嘛", f"{name}能先给我{short}一下再调到暖色嘛"
                yield f"方便替我把{name}给{v}了吗", f"假设把{name}给{v}了会发生什么"
                yield f"此刻能替我{short}一回{name}么", f"晚上九点能替我{short}一回{name}么"
                yield f"能否把{name}先{v}呀", f"能否把{name}的延时熄灯先{v}呀"
            else:
                yield f"你能不能现在就{v}{name}啊", f"同事问你能不能现在就{v}{name}啊"
                yield f"能不能帮我给{name}{short}一下呀", f"能不能教我给{name}{short}一下呀"
                yield f"麻烦现在把{name}给{v}好吗", f"假如现在把{name}给{v}会怎样"
                yield f"{name}可以帮我{v}不", f"{name}可以帮我{v}再调亮两档不"
                yield f"可不可以把{name}给我{short}了", f"可不可以把{name}给我{short}了再放下窗帘"
                yield f"你现在方便把{name}{v}吗", f"你明天下午方便把{name}{v}吗"
                yield f"能把{name}电源{v}一下吗", f"能把{name}自动调光{v}一下吗"
                yield f"帮我把{name}{short}下可以吧", f"帮我把{name}{short}下可以吧，先算了"


def make_split(original_training, original_test, replay):
    """Retain full positive/negative pairs, exclude overlaps by normalized text."""
    original_training, original_test = list(original_training), list(original_test)
    new_training, new_test = list(pairs(False)), list(pairs(True))
    reserved = {normalized(t) for t in replay}
    test = original_test + new_test
    seen = [normalized(t) for pair in test for t in pair]
    if len(set(seen)) != len(seen) or reserved.intersection(seen):
        raise ValueError("Duplicate evaluation text")
    reserved.update(seen)
    training = []
    for left, right in original_training + new_training:
        keys = {normalized(left), normalized(right)}
        if len(keys) != 2:
            raise ValueError("Conflicting pair")
        if not reserved.isdisjoint(keys):
            continue
        training.append((left, right))
        reserved.update(keys)
    if not training:
        raise ValueError("Empty training split")
    return training, original_test, new_test


def expand(group):
    return [(kind, text) for pair in group for kind, text in zip(("uniform", "other"), pair, strict=True)]
