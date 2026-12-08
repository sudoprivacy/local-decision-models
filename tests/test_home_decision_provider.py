import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "preview", Path(__file__).resolve().parents[1] / "scripts/home_decision_provider.py"
)
preview = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preview)


@pytest.mark.parametrize("kind,channel", [("panel_channel", 6), ("relay_channel", 2)])
def test_channel_observation_binds_one_typed_contact(kind, channel):
    obs = dict(device_kind=kind, device_index=1, channel=channel, online=True, contact_closed=False)
    text = "闭合办公室双路继电器1第2路触点" if kind == "relay_channel" else "闭合办公室开关面板1第6路触点"

    def frames(value):
        return [
            {"role": "system", "content": preview.CHANNEL_OBSERVATION_PREFIX + json.dumps(value)},
            {"role": "user", "content": text},
        ]

    assert preview.read_observation(frames(obs)) == obs
    for invalid in ({"contact_closed": 0}, {"device_kind": "light"}, {"channel": 0}, {"channel": channel + 1},
                    {"device_index": True}, {"online": False}, {"gateway_id": 123}):
        with pytest.raises(ValueError):
            preview.read_observation(frames({**obs, **invalid}))
    scorer = object.__new__(preview.Scorer)

    def choose(state, question, actions):
        assert state["user_request"] == text and state["channel"] == channel
        assert state["current_contact"] == "断开" and len(actions) == len(question["options"])
        return "close_contact", 4

    scorer.choose = choose
    result = scorer.observed_channel(text, obs)
    assert result["channel"] == channel and result["model_action"] == "close_contact"
    assert result["executed"] is False


def test_device_query_selects_between_sensor_properties_and_preserves_raw_request():
    target = {"device_kind": "motion_lux_sensor"}
    original = "查看办公室移动照度传感器1的照度"

    def frame(target):
        return [
            {"role": "system", "content": preview.DEVICE_QUERY_PREFIX + json.dumps(target)},
            {"role": "user", "content": original},
        ]

    assert preview.read_observation(frame(target)) == target
    with pytest.raises(ValueError):
        preview.read_observation(frame({**target, "node_id": 10}))
    with pytest.raises(ValueError):
        preview.read_observation(frame({"device_kind": "motor"}))
    scorer = object.__new__(preview.Scorer)

    def choose(state, question, options):
        assert state["user_request"] == original and state["device_kind"] == target["device_kind"]
        assert options == ["read_motion", "read_illuminance", "clarify"]
        return "read_illuminance", 2

    scorer.choose = choose
    result = scorer.device_query(original, target)
    assert result["executed"] is False and result["model_action"] == "read_illuminance"


def test_decision_uses_current_text_verbatim():
    assert (
        preview.last_user_text(
            [
                {"role": "user", "content": "旧请求"},
                {"role": "assistant", "content": "旧建议"},
                {"role": "user", "content": [{"type": "text", "text": "这次开灯"}]},
            ]
        )
        == "这次开灯"
    )


@pytest.mark.parametrize(
    ("text", "extra", "suggested"),
    [
        ("把办公室窗帘调到5%", {}, 5),
        ("把办公室窗帘调到105%", {}, None),
        ("不要把办公室窗帘调到5%", {}, None),
        ("把办公室窗帘调到5%", {"target": 15}, None),
        ("把办公室窗帘调到5%", {"calibrated": False}, None),
        ("把办公室窗帘调到5%", {"online": False}, None),
    ],
)
def test_curtain_suggestion_uses_current_observation_and_valid_absolute_request(text, extra, suggested):
    state = {"online": True, "calibrated": True, "position": 0, "target": 0, **extra}
    messages = [
        {"role": "system", "content": preview.CURTAIN_OBSERVATION_PREFIX + json.dumps(state)},
        {"role": "user", "content": text},
    ]
    scorer = object.__new__(preview.Scorer)

    def choose(observation, question, actions):
        assert observation["user_request"] == text
        assert observation["devices"][0]["target"] == state["target"]
        return "set_position", 7

    scorer.choose = choose
    result = scorer.observed_curtain(text, preview.read_observation(messages))
    assert result["proposed_position"] == suggested and result["executed"] is False


@pytest.mark.parametrize(
    "messages",
    [
        [],
        [{"role": "tool", "content": "on"}],
        [{"role": "user", "content": [{"type": "image_url"}]}],
        [{"role": "user", "content": [{"type": "text", "text": "开灯"}, {"type": "text"}]}],
        [{"role": "user", "content": "a" * 513}],
    ],
)
def test_unusable_turn_rejected(messages):
    with pytest.raises(ValueError):
        preview.last_user_text(messages)


@pytest.mark.parametrize("power", [True, False])
@pytest.mark.parametrize("lamp_name", [None, "走廊灯7"])
def test_observed_power_goes_into_scorer_without_fixture_state(power, lamp_name):
    scorer = object.__new__(preview.Scorer)
    scorer.state = {"property_schema": {}, "decision_rules": {}}
    scorer.question, scorer.actions = {}, ["turn_on", "keep"]
    seen = []

    def choose(state, question, actions):
        seen.append(state)
        return ("keep" if state["devices"][0]["properties"]["p"] else "turn_on"), 17

    scorer.choose = choose
    text = "打开" + (lamp_name or "办公室演示灯")
    reading = {"online": True, "power": power}
    if lamp_name is not None:
        reading["lamp_name"] = lamp_name
    observation = {
        "role": "system",
        "content": preview.OBSERVATION_PREFIX + json.dumps(reading),
    }
    turn = {"role": "user", "content": text}
    result = scorer.observed_power(text, preview.read_observation([observation, turn]))
    assert seen[0]["user_request"] == text and result["power_before"] is power
    assert seen[0]["devices"][0]["id"] == (lamp_name or "demo-light")
    assert result.get("lamp_name") == lamp_name
    assert result["mode"] == "advice" and result["executed"] is False
    assert (
        "proposed_call" not in result and preview.read_observation([{**observation, "role": "user"}]) is None
    )
    with pytest.raises(ValueError):
        preview.read_observation([observation, observation, turn])

def test_room_model_keeps_all_observations_and_original_turn(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    obs = {"observed_at": "2026-01-01T00:00:00+00:00", "devices": [
        {"label": "灯一", "online": True, "product_type": 3, "state": {"power": False}},
        {"label": "传感器一", "online": None, "product_type": 138, "state": {}},
    ]}
    text = "这边有点暗，能把灯一点亮吗？"
    def frame(observation, prefix=preview.ROOM_INVENTORY_PREFIX):
        return [{"role": "system", "content": prefix + json.dumps(observation)},
                {"role":"user", "content":text}]
    scorer = object.__new__(preview.Scorer)
    seen = []
    def choose(state, question, actions, *, require_full_input):
        assert require_full_input
        if ("room", "list_devices") in actions:
            assert state["用户原话"] == text
            return None, 3
        seen.append(state)
        assert state["用户原话"] == text and set(state["设备"]) == {"灯一", "传感器一"}
        assert state["设备"]["传感器一"]["illuminance_lux"] is None
        return ("灯一" if len(seen) == 1 else "turn_on"), 5
    scorer.choose = choose
    result = scorer.observed_room(text, preview.read_observation(frame(obs)))
    assert (result["target"], result["action"], result["inference_ms"], result["executed"]) == ("灯一","turn_on",13,False)
    assert len(seen) == 2 and seen[1]["选中的设备"] == "灯一"
    seen.clear()
    legacy = scorer.observed_room(text, preview.read_observation(frame(obs, preview.ROOM_OBSERVATION_PREFIX)))
    assert (legacy["target"], legacy["action"], legacy["inference_ms"]) == ("灯一", "turn_on", 10)
    with pytest.raises(ValueError):
        preview.read_observation(frame({**obs, "devices": [{**obs["devices"][0], "node_id": 123}]}))
    with pytest.raises(ValueError):
        preview.read_observation(frame({**obs, "devices": [obs["devices"][0], obs["devices"][0]]}))


def test_unknown_room_schema_does_not_fall_back_to_the_synthetic_preview():
    messages = [
        {"role": "system", "content": "residential.room.observation.v5\n{}"},
        {"role": "user", "content": "我觉得有点暗"},
    ]
    with pytest.raises(ValueError, match="unsupported residential observation schema"):
        preview.read_observation(messages)
    assert preview.read_observation(messages[1:]) is None



def test_room_with_tied_model_scores_requests_clarification(monkeypatch):
    import sys
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_room_selection

    scorer = object.__new__(preview.Scorer)
    scorer.engine = SimpleNamespace(template=SimpleNamespace(truncation_strategy="raise"))
    scores = iter([{"probabilities": [0.9, 0.1], "latency_ms": 3},
                   {"probabilities": [0.5, 0.5], "latency_ms": 7}])
    monkeypatch.setitem(sys.modules, "home_target_score",
                        SimpleNamespace(load_engine=None, score_options=lambda *args: next(scores)))

    def select(text, room, choose, **kw):
        choose({}, "范围", {"one": "甲", "two": "乙"})
        return choose({}, "目标", {"one": "甲", "two": "乙"})

    monkeypatch.setattr(home_room_selection, "select_room_action", select)
    reply = scorer.observed_room("模拟查询", {"observed_at": "2026-12-06T00:00:00Z", "devices": []})
    assert reply["target"] == reply["action"] == "clarify"
    assert reply["reason"] == "tied_model_scores" and reply["inference_ms"] == 10
    assert reply["executed"] is False


@pytest.mark.parametrize(("scope", "expected"), [("room", "list_devices"), ("device", "clarify")])
def test_room_pair_only_uses_target_scores_for_single_device_requests(monkeypatch, scope, expected):
    import sys
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    text = "看看这屋里装了哪些东西"
    scorer = object.__new__(preview.Scorer)
    engine = SimpleNamespace(max_batch_size=1, template=SimpleNamespace(truncation_strategy="left"))
    scorer.engine = engine

    def score_batch(current, questions):
        assert current is engine and engine.max_batch_size == 2
        assert engine.template.truncation_strategy == "raise"
        assert len(questions) == 2 and all(state["用户原话"] == text for state, _ in questions)
        first, second = [q["options"] for _, q in questions]
        scope_scores = [0.0] * len(first)
        scope_scores[0 if scope == "room" else 1] = 1.0
        return [scope_scores, [1 / len(second)] * len(second)], 71

    monkeypatch.setitem(sys.modules, "home_target_score", SimpleNamespace(score_option_batch=score_batch))
    room = dict(room_turn=True, observed_at="2026-12-08T00:00:00Z",
                devices=[dict(label="灯1", display_name="阅读灯", product_type=3, online=True, state={"power": False})])
    result = scorer.observed_room(text, room)
    assert result["action"] == expected and result["inference_ms"] == 71
    assert result["executed"] is False
    assert engine.max_batch_size == 1 and engine.template.truncation_strategy == "left"
