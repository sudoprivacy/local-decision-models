"""Cross first/second lamp goals independently, using synthetic language only.

The fixtures are for isolated training and assessment. Never use these phrases
to infer a device, predict an intent, or grant permission to perform a write.
"""

from itertools import combinations, permutations

from home_base_lamp_mentions import ROLES, questions
from home_base_lamp_state_pairs import Example

# Within each frame the second phrase can specify either final state or
# explicitly require no change. Neither punctuation nor the first verb
# predicts the second goal. Hold out entire frames, including both orders.
_TRAIN = (
    ("把{}打开", "把{}关闭", "{}得一直亮着", "{}得一直关着", "{}就按原来的来"),
    ("我要开{}", "我要关{}", "{}要处于打开状态", "{}要处于关闭状态", "{}要维持原状态"),
    ("开上{}", "关上{}", "{}是要亮的", "{}是要灭的", "{}还是原先那样"),
    ("帮忙开{}", "帮忙关{}", "把{}留亮", "让{}关好", "别动{}"),
    ("把{}点上", "把{}熄掉", "请保证{}开启", "请保证{}关闭", "请保证{}不变"),
    ("{}打开吧", "{}关掉吧", "{}请留着亮", "{}请留在关的状态", "{}请留在原状"),
    ("开启{}", "关闭{}", "我要{}是开着的", "我要{}是关着的", "我要{}不发生变化"),
    ("我要{}亮", "我要{}灭", "{}给我开着", "{}给我关着", "{}给我保持现在这样"),
    ("劳驾打开{}", "劳驾关掉{}", "{}还要亮", "{}还要灭", "{}还照旧"),
    ("{}开了吧", "{}关了吧", "{}调成开", "{}调成关", "{}不要调整"),
    ("把{}的电打开", "把{}的电关掉", "让{}处在点亮状态", "让{}处在熄灭状态", "让{}维持原来的状态"),
    ("替我把{}开了", "替我把{}关了", "{}开着别灭", "{}关着别亮", "{}别碰"),
    ("打开{}吧", "关闭{}吧", "让{}亮起来", "让{}灭下来", "让{}一切照旧"),
    ("{}帮我开开", "{}帮我关关", "{}得开着才行", "{}得关着才行", "{}可别动"),
    ("我想把{}打开", "我想把{}关掉", "确保{}亮起来", "确保{}熄掉", "确保{}保持不动"),
    ("{}现在开", "{}现在关", "把{}设为开启", "把{}设为关闭", "把{}留在当前状态"),
    ("请把{}开起来", "请把{}关起来", "{}维持点亮", "{}维持关灯状态", "{}维持眼下的情况"),
    ("给我点亮{}", "给我熄灭{}", "{}开着就行", "{}关着就行", "{}不去管它"),
    ("帮我打开{}", "帮我关掉{}", "{}必须处于亮灯状态", "{}必须处于灭灯状态", "{}必须保持现状"),
    ("{}开一下吧", "{}关一下吧", "{}继续亮着别关", "{}继续熄着别开", "{}继续保持原来那样"),
    ("麻烦开下{}", "麻烦关下{}", "{}得留在开的位置", "{}得留在关的位置", "{}得维持不变"),
    ("给{}通电开灯", "给{}关灯", "让{}一直开着", "让{}一直关着", "让{}保持现在的开关状态"),
    ("{}开起来", "{}关掉", "请把{}保持在开启状态", "请把{}保持在关闭状态", "请把{}保持在原来的样子"),
    ("请开{}", "请关{}", "把{}弄亮", "把{}熄了", "不用管{}"),
)
_TEST = (
    ("{}帮我点起来", "{}帮我熄了", "{}可得是开着的", "{}可得是关着的", "{}可别改啊"),
    ("开一开{}", "关一关{}", "我得让{}亮着", "我得让{}灭着", "我得让{}跟刚才一样"),
    ("帮忙把{}开上", "帮忙把{}关上", "{}留在亮灯状态就行", "{}留在熄灯状态就行", "{}留在原来的状态就行"),
    ("顺手点亮{}", "顺手熄掉{}", "{}务必要打开", "{}务必要关掉", "{}务必不要改动"),
    ("{}给我点亮", "{}给我熄了", "另请让{}常亮", "另请让{}熄灭", "另请不要碰{}"),
    ("麻烦把{}给开了", "麻烦把{}给关了", "记得{}得亮着", "记得{}得灭着", "记得{}不用动它"),
    ("{}请打开", "{}请关闭", "{}的开关放在开的位置", "{}的开关放在关的位置", "{}的开关保留在原位置"),
    ("给我开上{}", "给我关上{}", "{}要一直有光", "{}要一直熄着", "{}别去动它"),
    ("点一下{}让它亮", "关一下{}让它灭", "{}维持开灯", "{}维持熄灯", "{}维持现在的样子"),
    ("这会儿开{}", "这会儿关{}", "{}呢就让它亮", "{}呢就让它灭", "{}呢别做任何改变"),
    ("我需要打开{}", "我需要关掉{}", "让{}保持点亮状态", "让{}保持熄灭状态", "让{}保持原有状态"),
    ("{}开开吧", "{}关关吧", "同时给我把{}点起来", "同时给我把{}灭了", "同时保留{}现状"),
)
_COLLECTIVE = {
    "train": (
        "打开{}和{}",
        "关闭{}和{}",
        "{}和{}都要亮",
        "{}和{}都要灭",
        "让{}跟{}同时开着",
        "让{}跟{}同时关着",
        "帮我把{}、{}一起点亮",
        "帮我把{}、{}一起熄灭",
    ),
    "test": (
        "{}还有{}全给我打开",
        "{}还有{}全给我关掉",
        "{}跟{}这两个都开起来",
        "{}跟{}这两个都关掉",
        "请同时点亮{}与{}",
        "请同时熄灭{}与{}",
        "把{}和{}这两盏灯留在开启状态",
        "把{}和{}这两盏灯留在关闭状态",
    ),
}


def crossed(catalog, *, split):
    questions("contract", catalog)
    if any(a in b for a, b in permutations(catalog, 2)):
        raise ValueError("overlapping_lamp_names")
    if split not in ("train", "test"):
        raise ValueError("invalid_split")
    pairs = tuple(combinations(catalog, 2))

    def row(text, key, a, first, b, second):
        roles = {a: first, b: second}
        return Example(text, key, tuple(ROLES.index(roles.get(n, "absent")) for n in catalog))

    for i, frame in enumerate(_TRAIN if split == "train" else _TEST):
        a, b = pairs[i % 6]
        if i // 6 % 2:
            a, b = b, a
        for j, first in enumerate(("on", "off")):
            for k, second in enumerate(("on", "off", "preserve")):
                left, right = frame[j].format(a), frame[2 + k].format(b)
                for x, y in ((left, right), (right, left)):
                    yield row(f"{x}，{y}", f"split-{split}-{i}", a, first, b, second)

    for i, pattern in enumerate(_COLLECTIVE[split]):
        state = ("on", "off")[i % 2]
        for a, b in pairs:
            if i // 2 % 2:
                a, b = b, a
            yield row(pattern.format(a, b), f"shared-{split}-{i // 2}", a, state, b, state)
