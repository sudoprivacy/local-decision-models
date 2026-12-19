"""Guard the read-only column trial against order, alias and input changes."""

import json
from itertools import permutations

import pytest
from trial_read_columns import decode, encode, encode_readings


def test_shared_keys_only_for_identical_order_and_rows_stay_in_place():
    state = {"首": None, "设备": {"灯一": {"在线": True, "值": 0}, "按钮": {"值": True, "在线": False},
                              "灯二": {"在线": None, "值": 1}}, "尾": True}
    data = encode(state)
    assert data == ('{"首":null,"设备列":{"1":["在线","值"],"2":["值","在线"]},'
                    '"设备":{"灯一":[1,true,0],"按钮":[2,true,false],"灯二":[1,null,1]},"尾":true}')
    assert json.dumps(decode(data)) == json.dumps(state)


def test_each_device_order_preserves_original_words_channels_and_optional_values():
    devices = {
        '  灯, "一" ': {"类型": "灯", "亮度": 10.0, "名称": '一"二', "状态": None},
        "面板一": {"类型": "面板", "各路": {"2": True, "1": False}, "背光": False},
        "面板二": {"类型": "面板", "各路": {"1": True}},
        "灯二": {"类型": "灯", "亮度": 75, "名称": "并排  空格", "状态": False},
        "传感器": {"类型": "传感器", "照度": 0, "移动": None},
    }
    for order in permutations(devices):
        state = {"设备": {k: devices[k] for k in order}, "说明": ["a", "b"],
                 "用户原话": '  "灯一,"   的状态呢？\n'}
        same = json.dumps(state)
        packed = encode(state)
        assert json.dumps(decode(packed)) == same == json.dumps(state)


@pytest.mark.parametrize("state", [
    {}, {"设备": [], "设备列": {}}, {"设备": {"a": []}}, {"设备": {"a": {2: True}}},
    {"设备": {}, "设备列": []}, {"设备": {"a": {"值": float("nan")}}}, {"设备": {1: {}}},
])
def test_invalid_or_reserved_input_fails(state):
    with pytest.raises(ValueError):
        encode(state)


@pytest.mark.parametrize(("columns", "row"), [
    (["a"], []), (["x"], [True, "a"]), (["a"], [2, False]), (["a", "b"], [1, 0]),
    (["a", "a"], [1, 1, 2]), (["a"], [1, 1, 2]), ([1], [1, 4]),
])
def test_invalid_encoded_row_fails(columns, row):
    with pytest.raises(ValueError):
        decode(json.dumps({"设备列": {"1": columns}, "设备": {"x": row}}))


@pytest.mark.parametrize("visible", [True, False])
def test_named_records_keep_aliases_and_independent_demo_flags(visible):
    devices = {
        "灯1": {"类型": "灯", "在线": True, "电源": False, "网关名称": "主灯", "演示灯": True},
        "面板2": {"类型": "面板", "在线": None, "触点": {"2": False, "1": True}},
        "灯3": {"类型": "灯", "在线": False, "电源": None, "网关名称": "  二  "},
    }
    for names in permutations(devices):
        state = {"时间": "now", "设备": {k: devices[k] for k in names}, "原话": "  测试？\n"}
        old = json.dumps(state)
        result = json.loads(encode_readings(state, keep_online=visible))
        assert list(result["设备"]) == list(names)
        assert result["读数列"]["灯"] == (["电源"] if visible else ["在线", "电源"])
        assert result["设备"]["灯1"]["演示灯"] is True
        assert result["设备"]["灯3"]["网关名称"] == "  二  "
        assert "演示灯" not in result["设备"]["灯3"]
        assert result["原话"] == state["原话"] and old == json.dumps(state)


def test_inconsistent_column_layout_stays_in_original_format():
    a = {"类型": "灯", "在线": True, "电源": False}
    b = {**a, "亮度": None}
    assert encode_readings({"设备": {"1": a, "2": b}}, keep_online=True) is None
    c = {"类型": "灯", "电源": True, "网关名称": "一", "亮度": 10}
    assert encode_readings({"设备": {"1": c}}, keep_online=False) is None
    with pytest.raises(ValueError):
        encode_readings({"设备": {}, "读数列": {}}, keep_online=True)
