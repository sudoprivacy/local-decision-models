"""Synthetic offline scope checks. Never parse a requested action or dispatch a change."""

import re

from home_family_review_cases import normalized

SERIES = ("拱门灯带", "酒柜灯", "壁画灯", "脚线灯带")
WHOLE = ("咱这屋所有的灯", "屋内所有光源", "房间里头的灯", "这一屋的照明灯")
COMMANDS = (
    ("给我把{}都点亮呗", "给我把{}都熄掉呗"),
    ("{}通通打开，辛苦啦", "{}通通关上，辛苦啦"),
    ("现在麻烦开一下{}吧", "现在麻烦关一下{}吧"),
    ("帮着让{}亮起来吧", "帮着让{}灭掉吧"),
)


def cases():
    """Use new names in the same grammatical surroundings and separate controls."""
    for name, room in zip(SERIES, WHOLE, strict=True):
        for positive, negative in COMMANDS:
            for template, direction in ((positive, "on"), (negative, "off")):
                yield name, "only", direction, template.format(name)
                yield name, "all", direction, template.format(room)
                yield name, "hold", direction, template.format(name + "2")
        for verb, direction in (("打开", "on"), ("关掉", "off")):
            yield name, "all", direction, f"把每盏灯都{verb}，{name}也算上哈"
            yield name, "except", direction, f"请把别的灯一块儿{verb}，{name}保持原样啊"
            yield name, "only", direction, f"请{verb}那两盏{name}，旁的都不动"
            yield name, "hold", direction, f"有人问我怎么{verb}这一组{name}呢"
            yield name, "hold", direction, f"等会再把{name}全都{verb}，现在先算了"
            yield name, "hold", direction, f"给我写一句{verb}{room}的示范口令吧"
            yield name, "hold", direction, f"先别给我{verb}{room}啊"
            yield name, "hold", direction, f"请把{name}全{verb}，再把屋里的窗帘也拉一下"


def referenced_series(raw, inventory, *, named_indices=frozenset()):
    """Ground series mentions using numbered names in this fixture's catalog only."""
    groups = {}
    keys = [normalized(item) for item in inventory]
    if not keys or not all(keys) or len(set(keys)) != len(keys):
        raise ValueError("Ambiguous inventory")
    for i, key in enumerate(keys):
        m = re.fullmatch(r"(.+?)[_-]?([0-9]+)", key)
        if m:
            groups.setdefault(m[1], {}).setdefault(m[2], set()).add(i)
    text = normalized(raw)
    found = {}
    for name, ids in groups.items():
        indices = frozenset().union(*ids.values())
        if len(ids) > 1 and (name in text or not indices.isdisjoint(named_indices)):
            found[name] = indices
    return found


def mentioned_series(raw, inventory):
    return frozenset(referenced_series(raw, inventory))


def compare(raw, inventory, specialist, general):
    """Offline sensitivity analysis. A missing model vote stays missing."""
    series = mentioned_series(raw, inventory)
    if len(series) > 1:
        return None
    return specialist if series else general
