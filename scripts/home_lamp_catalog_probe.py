"""Offline scope diagnostic. These questions cannot produce a device command."""

import re


def families(names):
    """Propose named subsets using only the registered catalog, never the prompt."""
    if not names or not all(isinstance(n, str) and n.strip() for n in names) or len(set(names)) != len(names):
        raise ValueError("Expected unique names")
    groups = {}
    for name in names:
        stem = re.sub(r"[\s_-]*[0-9]+$", "", name).strip()
        if stem:
            groups.setdefault(stem, []).append(name)
    return {key: tuple(sorted(group)) for key, group in groups.items() if 1 < len(group) < len(names)}


def questions(raw, names):
    """Contrast the entire room with an entire class, in opposite option orders."""
    groups = families(names)
    if not groups or len(groups) + 2 > 16:
        return []
    room = tuple(sorted(names))
    brief = {room: "所有灯具，涵盖每一种灯"}
    explicit = {(): "其他范围、需分别处理、或没有要求现在开关"}
    for kind, members in groups.items():
        brief[members] = f"只操作全部{kind}，不涉及其他种类"
        others = [n for n in names if n not in members]
        explicit[members] = "操作" + "、".join(members) + "，保留" + "、".join(others)
    brief[()] = "其他要求，包括只操作个别灯、保留某一盏、查询、否定、推迟"
    explicit[room] = "操作房间里的每一盏灯，无需保留任何灯"
    description = {key: list(group) for key, group in groups.items()}
    return [
        ({"员工原话": raw, "全部灯具": list(names), "同类灯具": description},
         "哪项准确描述这次要统一开关的完整范围？注意全部某类与全屋的区别。", brief),
        ({"员工原话": raw, "同类灯具": description, "全屋清单": list(names)},
         "哪一行名单恰好满足用户现在的操作要求？不多选也不漏选。", explicit),
    ]


def contrasts():
    """Return test inputs paired with exact scope labels, not executable operations."""
    for kind, other, spare in (("壁灯", "吸顶灯", "床头灯"), ("吊灯", "台灯", "落地灯"),
                               ("轨道灯", "镜前灯", "夜灯")):
        a, b = kind + "1", kind + "2"
        registered = [a, other, b, spare]
        for names in (registered, registered[::-1]):
            for key, phrases in (
                ("family", [f"把所有{kind}关一下", f"打开全部{kind}", f"{kind}全都给我点亮吧",
                            f"帮忙把这两盏{kind}关了", f"只开{kind}，别的不用动", f"把{a}跟{b}都关了",
                            f"除了{other}和{spare}，其余都打开", f"{other}和{spare}保留，其他灯关掉"]),
                ("room", ["灯都开起来吧", "所有灯给我关上", "整屋的照明全打开", "全屋熄灯吧"]),
                ("other", [f"只开{a}", f"关掉{b}", f"除了{kind}别的都打开", f"{kind}别动，其他灯都关了",
                           f"关{a}开{b}", f"把{kind}调暗点", f"所有{kind}开着吗", f"怎么打开全部{kind}",
                           f"明天再关所有{kind}", f"先不要开{kind}", f"别把所有灯都给关了", f"给我抄一遍打开全部{kind}"]),
            ):
                for raw in phrases:
                    yield names, raw, key
