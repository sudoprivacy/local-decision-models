import json
from copy import deepcopy

import pytest
from home_control_context_probe import control_context
from home_room_selection import room_state


def fixture():
    devices = [
        {"label": "冷暖灯1", "display_name": "左边", "demo_lamp": True, "product_type": 3,
         "online": True, "state": {"brightness_percent": 100, "power": False}},
        {"label": "开关1", "product_type": 13, "online": True,
         "state": {"channel_power": {"1": True, "2": None}, "backlight_on": False}},
        {"label": "冷暖灯2", "product_type": 3, "online": False, "state": {}},
        {"label": "冷暖灯3", "product_type": 3, "online": True, "state": {"power": True}},
    ]
    return room_state({"devices": devices, "observed_at": "2026-12-17T06:00:00+00:00"})[0]


@pytest.mark.parametrize("layout", ["ordered", "tables", "original"])
def test_exact_control_content(layout):
    state = fixture()
    before = deepcopy(state)
    body = json.loads(json.dumps(control_context(state, layout)))
    assert before == state
    if layout == "tables":
        devices = {}
        for t in body.pop("设备表"):
            for name, *values in t["读数"]:
                devices[name] = {"类型": t["类型"], **dict(zip(t["列"][1:], values, strict=True))}
        body["设备"] = devices
    if layout == "ordered":
        fields = body.pop("设备字段表（每行首项是字段表序号，从0开始）")
        assert len(fields) == 3
        assert list(body["设备"]) == list(before["设备"])
        body["设备"] = {name: dict(zip(fields[row[0]], row[1:], strict=True))
                      for name, row in body["设备"].items()}
    assert body == before


def test_no_implicit_layout():
    with pytest.raises(ValueError, match="layout"):
        control_context(fixture(), "default")
