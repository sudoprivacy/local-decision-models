"""Lossless device-column experiment for the read-only target ballot.

The first integer in each device row indexes the ordered field names. Never
regroup or sort devices. Keep the ballot, user text and non-device data intact.
This trial module does not change the employee scorer or contact a gateway.
"""

import json


def _emit(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def encode(state):
    if not isinstance(state, dict) or "设备列" in state or not isinstance(state.get("设备"), dict):
        raise ValueError("Expected a room without reserved column metadata")
    indexes, fields, rows = {}, {}, {}
    for label, device in state["设备"].items():
        if not isinstance(label, str) or not isinstance(device, dict):
            raise ValueError("Expected a named device record")
        keys = tuple(device)
        if not all(isinstance(name, str) for name in keys):
            raise ValueError("Expected string column names")
        if keys not in indexes:
            indexes[keys] = len(indexes) + 1
            fields[str(indexes[keys])] = keys
        rows[label] = [indexes[keys], *device.values()]
    packed = {}
    for key, value in state.items():
        if key == "设备":
            packed["设备列"] = fields
            packed[key] = rows
        else:
            packed[key] = value
    result = _emit(packed)
    if _emit(decode(result)) != _emit(state):
        raise ValueError("Room order, observation or user text changed during packing")
    return result


def decode(text):
    obj = json.loads(text)
    if not isinstance(obj, dict) or not isinstance(obj.get("设备列"), dict) or not isinstance(obj.get("设备"), dict):
        raise ValueError("Invalid column envelope")
    fields = obj.pop("设备列")
    devices = {}
    for label, row in obj["设备"].items():
        if not isinstance(row, list) or not row or type(row[0]) is not int or row[0] < 1:
            raise ValueError("Invalid device row")
        names = fields.get(str(row[0]))
        if (not isinstance(names, list) or not all(isinstance(k, str) for k in names)
                or len(set(names)) != len(names)):
            raise ValueError("Invalid device columns")
        devices[label] = dict(zip(names, row[1:], strict=True))
    obj["设备"] = devices
    return obj


def encode_readings(state, *, keep_online):
    """Share only reading names by device type. Return None to retain the original format."""
    if ("读数列" in state or type(keep_online) is not bool or not isinstance(state.get("设备"), dict)):
        raise ValueError("Unexpected room or layout")
    visible = {"类型", "网关名称", "演示灯"}
    if keep_online:
        visible.add("在线")
    columns, rows = {}, {}
    for label, record in state["设备"].items():
        if (not isinstance(record, dict) or not isinstance(record.get("类型"), str)
                or "读数" in record or not isinstance(label, str)):
            raise ValueError("Unexpected device")
        kind = record["类型"]
        keys = [name for name in record if name not in visible]
        if not keys or keys != columns.setdefault(kind, keys):
            return None
        # Non-adjacent fields cannot be grouped without changing field order.
        start = list(record).index(keys[0])
        if list(record)[start:start + len(keys)] != keys:
            return None
        row = {}
        for name, value in record.items():
            if name in visible:
                row[name] = value
            elif name == keys[0]:
                row["读数"] = [record[key] for key in keys]
        rows[label] = row
    output = {}
    for key, value in state.items():
        if key == "设备":
            output["读数列"] = columns
            output[key] = rows
        else:
            output[key] = value
    text = _emit(output)
    check = json.loads(text)
    layouts = check.pop("读数列")
    for label, device in check["设备"].items():
        restored = {}
        for key, value in device.items():
            if key == "读数":
                restored.update(zip(layouts[device["类型"]], value, strict=True))
            else:
                restored[key] = value
        check["设备"][label] = restored
    if _emit(check) != _emit(state):
        raise ValueError("Observation changed during packing")
    return text
