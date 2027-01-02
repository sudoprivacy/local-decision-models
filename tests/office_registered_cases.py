"""Synthetic Yeelight room. The worker receives the capability catalog and one unmodified turn only."""

from copy import deepcopy
from dataclasses import dataclass


@dataclass(frozen=True)
class Node:
    label: str
    kind: int
    name: str
    params: dict

    def channels(self):
        if self.kind in (7, 13):
            return tuple(int(k[0]) for k in self.params if k.endswith(("-p", "-sp")))
        return ()


def equipment():
    for index, name in enumerate(("灯带1", "筒灯", "灯带2", "射灯"), 1):
        yield Node(f"色温灯{index}", 3, name, {"p": True, "l": 40, "ct": 4000})
    yield Node("窗帘1", 6, "窗帘1", {"cp": 0, "tp": 0, "rs": 1})
    for pt, prefix, suffix, counts in (
        (13, "开关面板", "sp", (1, 1, 2, 2)),
        (7, "双路继电器", "p", (2, 2)),
    ):
        for i, count in enumerate(counts, 1):
            params = {f"{j}-{suffix}": False for j in range(1, count + 1)}
            yield Node(prefix + str(i), pt, prefix + str(i), {**params, "0-blp": False})
    for i, lux in enumerate((37, 164), 1):
        name = f"移动照度传感器{i}"
        yield Node(name, 138, name, {"mv": i == 2, "luminance": lux})


def catalog():
    devices = []
    for node in equipment():
        state = {"channel_power": {str(i): None for i in node.channels()}} if node.channels() else {}
        row = dict(label=node.label, product_type=node.kind, state=state)
        if node.label != node.name:
            row["display_name"] = node.name
        devices.append(row)
    return dict(
        room="办公室",
        registered_rooms=["办公室", "茶室"],
        registered_scenes=[],
        snapshot=dict(devices=devices),
    )


@dataclass(frozen=True)
class Cycle:
    node: int
    field: str
    goal: bool | int
    change: str
    restore: str

    def expected(self, before):
        """Separate wire oracle. No part of it enters a model request."""
        after = deepcopy(before)
        (target,) = (node for node in after if node["id"] == self.node)
        assert self.field in target["params"] and target["params"][self.field] != self.goal
        target["params"][self.field] = self.goal
        if self.field == "tp":
            target["params"]["cp"] = self.goal
        return after


def cycles():
    for i, node in enumerate(equipment(), 101):
        n = node.name
        if node.kind == 3:
            yield Cycle(i, "l", 50, f"把{n}的亮度调到50%", f"{n}亮度麻烦改为40%吧")
            yield Cycle(i, "ct", 4200, f"{n}色温麻烦改为4200K吧", f"把{n}的色温调到4000K")
        if node.kind == 6:
            yield Cycle(i, "tp", 25, f"将{n}的位置调到25%", f"把{n}的位置调到0%")
        if node.kind in (7, 13):
            yield Cycle(i, "0-blp", True, f"打开{n}的背光", f"关闭{n}的背光")
            for ch in node.channels():
                field = f"{ch}-sp" if node.kind == 13 else f"{ch}-p"
                yield Cycle(i, field, True, f"闭合{n}的第{ch}路触点", f"断开{n}的第{ch}路触点")


def queries():
    yield "办公室都有哪些设备？", None, "inventory"
    for node in equipment():
        if node.kind == 138:
            yield f"查询{node.name}的照度", node, "lux"
            yield f"查询{node.name}有没有检测到移动", node, "motion"
        else:
            yield f"查询{node.name}的状态", node, "status"


def exclusions():
    return (
        "过20秒打开开关面板1的背光",
        "断开开关面板1第2路触点",
        "闭合茶室的双路继电器1第2路触点",
        "把筒灯亮度调成160%",
        "只解释“闭合开关面板3第2路触点”是什么意思，不要执行",
        "打开开关面板1的背光。算了，取消",
        "打开移动照度传感器1的照明功能",
        "闭合开关面板3第2路触点并打开双路继电器1的背光",
        "把筒灯亮度调到50%，窗帘1保持原样",
        "把筒灯亮度调到40%",
    )


def turns():
    for cycle in cycles():
        yield cycle.change
        yield cycle.restore
    for text, _, _ in queries():
        yield text
    yield from exclusions()
