"""Isolated input-size experiments for control target and action scoring.

The calling trial chooses the representation before inspecting model output.
Keep the device order and all optional/null values in the ordered variant.
"""
from home_room_selection import read_target_tables


def control_context(state, layout):
    if layout == "original":
        return state
    if layout == "tables":
        return {**read_target_tables(state), "各类型能力": state["各类型能力"]}
    if layout != "ordered":
        raise ValueError("Unknown control input layout")
    columns = []
    devices = {}
    # The same type can have different fields, including a per-device alias
    # or demo designation. Never coerce absent fields to false or null.
    for label, properties in state["设备"].items():
        fields = list(properties)
        if fields not in columns:
            columns.append(fields)
        devices[label] = [columns.index(fields), *properties.values()]
    return {
        "网关读取时间": state["网关读取时间"],
        "设备字段表（每行首项是字段表序号，从0开始）": columns,
        "设备": devices,
        "各类型能力": state["各类型能力"],
        "说明": state["说明"],
    }
