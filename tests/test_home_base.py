"""Pure contract tests. No model or site is contacted."""

import json
from dataclasses import asdict
from itertools import product

import pytest

from ldm import home_base as h
from ldm.home_base_yeelight import advise, from_profile, from_snapshot
from ldm.home_profile import build_home_profile


def fixture():
    return h.Room(
        "测试空间",
        (
            h.Device("灯1", "lamp"),
            h.Device("灯10", "lamp"),
            h.Device("侧帘", "curtain"),
            h.Device("开关", "panel", (1, 3)),
            h.Device("继电器", "relay", (1, 2)),
            h.Device("探头", "sensor"),
            h.Device("离开", "scene"),
        ),
    )


def pick(room, text, *votes):
    rows = h.questions(room, text)
    calls = []

    def score(data):
        assert not calls
        calls.append(True)
        assert data == [(r["state"], r["question"]) for r in rows]
        assert all(a["用户原话"] == text and "gold" not in b for a, b in data)
        return [[float(k == v) for k in row["codes"]] for row, v in zip(rows, votes, strict=True)], 11

    receipt = advise(room, text, score)
    assert calls == [True] and receipt["mode"] == "advice" and receipt["executed"] is False
    assert receipt["request_binding"] == h.digest(room, text) and receipt["inference_ms"] == 11
    return receipt


@pytest.mark.parametrize(
    "text,choices,goal",
    [
        ("查询探头照度", ("read", "lux"), [{"device": "探头", "operation": "lux"}]),
        ("开关第3路断开", ("one", "open:3"), [{"device": "开关", "operation": "open", "channel": 3}]),
        (
            "把灯10调到4500K",
            ("one", "kelvin:4500"),
            [{"device": "灯10", "operation": "kelvin", "value": 4500}],
        ),
        ("把侧帘设到0％", ("one", "position:0"), [{"device": "侧帘", "operation": "position", "value": 0}]),
        (
            "灯10调到45%，关灯1",
            ("pair", "brightness:45", "off"),
            [
                {"device": "灯10", "operation": "brightness", "value": 45},
                {"device": "灯1", "operation": "off"},
            ],
        ),
        (
            "灯10亮，拉上侧帘",
            ("pair", "on", "fully_closed"),
            [{"device": "灯10", "operation": "on"}, {"device": "侧帘", "operation": "fully_closed"}],
        ),
        ("离开", ("one", "run"), [{"device": "离开", "operation": "run"}]),
        (
            "打开所有灯",
            ("all_on",),
            [{"device": "灯1", "operation": "on"}, {"device": "灯10", "operation": "on"}],
        ),
    ],
)
def test_single_batch_uses_model_and_preserves_binding(text, choices, goal):
    assert pick(fixture(), text, *choices)["steps"] == goal


def test_full_plan_and_independent_review():
    room = fixture()
    raw = "灯10别碰，只点亮灯1"
    out = pick(room, raw, "one", "preserve", "on")
    assert out["steps"] == [{"device": "灯1", "operation": "on"}] and out["preserve"] == ["灯10"]
    assert pick(room, raw, "mentor", "stop", "stop")["route"] == "mentor"
    assert pick(room, raw, "stop", "on", "off")["steps"] == []
    for intent, a, b in [
        ("one", "on", "off"),
        ("pair", "on", "preserve"),
        ("read", "on", "off"),
        ("pair", "status", "on"),
        ("pair", "stop", "off"),
        ("one", "preserve", "preserve"),
    ]:
        assert pick(room, raw, intent, a, b)["route"] == "stop"
    assert h.resolve(room, raw, ["one", None, "on"]).route == "stop"


@pytest.mark.parametrize(
    "text,votes",
    [
        ("灯10开", ["one", "on", "on"]),
        ("把继电器第三路接通", ["one", "close:3"]),
        ("给探头通电", ["one", "on"]),
        ("开关第2路接通", ["one", "close:2"]),
        ("把灯1调到20.5%", ["one", "brightness:5"]),
        ("给灯1调到-20%", ["one", "brightness:20"]),
        ("把灯1设成8500K", ["one", "kelvin:8500"]),
        ("把灯1调高点", ["one", "brightness:80"]),
        ("测下继电器", ["read", "motion"]),
        ("灯1、灯10还有侧帘都打开", ["one"]),
        ("灯10怎么调", ["read", True]),
        ("灯1调到50%", ["one", "brightness:55"]),
    ],
)
def test_unavailable_actions_rejected(text, votes):
    with pytest.raises(ValueError):
        h.resolve(fixture(), text, votes)


def test_sensor_never_writes_even_on_wrong_model_output():
    room = fixture()
    raw = "探头怎么了"
    for votes in product(*(r["codes"] for r in h.questions(room, raw))):
        assert h.resolve(room, raw, votes).route != "write"


def test_discovery_channels_unknowns_and_room_membership():
    source = {
        "rooms": [{"id": 2, "n": "房间甲"}, {"id": 3, "n": "房间乙"}],
        "nodes": [
            {"id": 11, "pt": 3, "n": "台灯", "params": {"p": True}},
            {"id": 12, "pt": 13, "n": "按钮", "params": {"1-sp": False, "3-sp": True}},
            {"id": 14, "pt": 7, "n": "模块", "params": {"1-p": True, "2-p": False}},
            {"id": 15, "pt": 138, "n": "探测器"},
            {"id": 16, "pt": 6, "n": "百叶帘"},
            {"id": 17, "pt": 3, "n": "未选房间"},
        ],
        "scenes": [{"id": 9, "n": "不能直接登记"}],
    }
    profile = build_home_profile(source, "a" * 32, "2026-12-01T10:00:00+08:00")
    topology = [dict(id=r["id"], roomid=3 if r["id"] == 17 else 2, nt=2) for r in source["nodes"]]
    room = from_profile(profile, topology, 2, registered_scenes=("本地场景",))
    assert room.devices[1] == h.Device("按钮", "panel", (1, 3))
    assert room.devices[2] == h.Device("模块", "relay", (1, 2))
    assert {d.kind for d in room.devices} == set(h.KINDS)
    assert "未选房间" not in str(room) and "不能直接登记" not in str(room)
    assert "a" * 32 not in json.dumps(asdict(room))
    with pytest.raises(ValueError):
        from_profile(profile, topology[:-1], 2)


def test_site_aliases_and_configuration_do_not_reach_model():
    snapshot = {
        "devices": [
            {
                "label": "L",
                "display_name": "灯10",
                "product_type": 3,
                "state": {"power": False},
                "id": "LOCAL_ONLY",
            },
            {"label": "面板", "product_type": 13, "state": {"channel_power": {"1": True}}},
        ],
        "request_id": "LOCAL_ONLY",
    }
    room = from_snapshot("房间", snapshot)
    assert room.devices == (h.Device("灯10", "lamp"), h.Device("面板", "panel", (1,)))
    assert "LOCAL_ONLY" not in str(h.questions(room, "灯10开一下"))
    snapshot["devices"][1]["display_name"] = "灯10"
    with pytest.raises(ValueError):
        from_snapshot("房间", snapshot)


@pytest.mark.parametrize("channel", [0, True, 7, 1.5, "2"])
def test_invalid_channels(channel):
    with pytest.raises(ValueError):
        h.Device("测试", "panel", (channel,))


def test_loss_and_inference_are_separate():
    r = fixture()
    t = "灯10打开"
    qs = h.questions(r, t)
    labels = ["one", "on"]
    for row, item, label in zip(qs, h.training_rows(r, t, labels), labels, strict=True):
        assert json.loads(item["state"]) == row["state"] and "gold" not in row["question"]
        assert item["questions"][0] == row["question"] | {"gold": row["codes"].index(label)}
    for bad in (["one", "stop"], ["pair", "on"], ["stop", "off"], ["mentor", "on"], ["one", None]):
        with pytest.raises(ValueError):
            h.training_rows(r, t, bad)


def test_no_partial_scoring_or_nan_and_no_cache_on_other_rooms():
    r = fixture()
    text = "设备清单"
    assert h.infer(r, text, lambda rows: ([[0.5, 0.5, 0, 0, 0]], 1))[0].route == "stop"
    for probs in (
        [float("nan"), 0, 1, 0, 0],
        [0.2, 0.1, 0.1, 0.1, 0.1],
        [False, 0, 0, 0, 1],
        [0, 1],
        [-0.1, 1, 0.1, 0, 0],
    ):
        with pytest.raises(ValueError):
            h.infer(r, text, lambda rows: ([probs], 1))

    def mutated(rows):
        rows[0][0]["用户原话"] = "别的"
        return [[1, 0, 0, 0, 0]], 2

    with pytest.raises(ValueError):
        h.infer(r, text, mutated)
    assert h.digest(r, text) != h.digest(h.Room("另一间", r.devices), text)
