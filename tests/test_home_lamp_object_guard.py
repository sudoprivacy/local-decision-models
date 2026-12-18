import pytest
from home_lamp_object_guard import review_lamp_object, task_for_named_lamp

DEVICES = [
    {"product_type": 3, "display_name": "走廊灯1", "label": "灯一"},
    {"product_type": 7, "label": "面板1", "display_name": "门边开关"},
]
ADVICE = {"target": "面板1", "action": "backlight_off", "mode": "advice", "executed": False,
          "model": "fixture", "observed_at": "fixture", "inference_ms": 1, "room_backlight": {"goal": False}}


@pytest.mark.parametrize("before, action", [(True, "turn_off"), (False, "turn_on")])
def test_named_task_only_overrides_a_matching_single_changed_lamp(before, action):
    original, named = object(), object()
    lamp = {**DEVICES[0], "state": {"power": before}, "online": True}
    room = {"observed_at": "fixture", "devices": [lamp, DEVICES[1]]}
    raw = "能帮我弄一下走廊灯1吗"
    advice = dict(action=action, target=lamp["label"], mode="advice", executed=False, observed_at="fixture")
    assert task_for_named_lamp(advice, raw, room, original, named) is named
    assert task_for_named_lamp(advice, raw, room, original, None) is original
    for change in ({"executed": True}, {"mode": "preview"}, {"observed_at": "old"}, {"members": ["灯一"]},
                   {"target": "面板1"}, {"target": "group"}, {"action": "clarify"}, {"action": "read"}):
        assert task_for_named_lamp({**advice, **change}, raw, room, original, named) is original
    for text in ("走廊灯11", "走廊灯1、灯一", "把灯开一下"):
        assert task_for_named_lamp(advice, text, room, original, named) is original
    for change in ({"online": False}, {"state": {}}, {"state": {"power": not before}}, {"product_type": 7}):
        assert task_for_named_lamp(advice, raw, {**room, "devices": [{**lamp, **change}]},
                                   original, named) is original
    for other in (lamp, {**lamp, "label": "灯二"}):
        assert task_for_named_lamp(advice, raw, {**room, "devices": [lamp, other]}, original, named) is original


@pytest.mark.parametrize("text", ["走廊灯1的状态指示关上", "关走廊灯1的背光", "关面板12指示，别碰走廊灯1"])
@pytest.mark.parametrize("action", ["backlight_on", "backlight_off"])
def test_named_lamp_does_not_refer_to_other_backlight(text, action):
    original = {**ADVICE, "action": action}
    result = review_lamp_object(original, text, DEVICES, [], None)
    assert result["action"] == "clarify" and result["target"] is None
    assert not result["executed"] and "room_backlight" not in result
    assert "room_backlight" in original


@pytest.mark.parametrize("text", ["关面板1背光", "走廊灯1别动，关门边开关背光", "关面板1背光并保留走廊灯1",
                                  "走廊灯11的指示关了", "关闭墙上开关的背光"])
def test_guard_does_not_override_an_explicit_panel_or_invent_a_lamp_reference(text):
    assert review_lamp_object(ADVICE, text, DEVICES, [], None) is ADVICE


def test_reject_malformed_and_preserve_other_actions():
    with pytest.raises(ValueError):
        review_lamp_object({**ADVICE, "executed": True}, "走廊灯1", DEVICES, [], None)
    for action in ("read", "hold", "future_rule", "open_contact", "dim"):
        item = {**ADVICE, "action": action}
        assert review_lamp_object(item, "走廊灯1", DEVICES, [], None) is item


def test_nested_observer_is_restored_even_on_a_failed_turn(monkeypatch):
    from home_jev_choice_readout import purpose_collector
    from home_lamp_object_guard import capture_lamp_object

    seen = []
    with pytest.raises(ValueError, match="fresh"):
        with capture_lamp_object("甲", None, []):
            pytest.fail()
    sentinel = object()

    def prior(hidden, ids):
        seen.append((hidden, ids))

    token = purpose_collector.set(prior)
    monkeypatch.setattr("home_lamp_object_guard.capture", lambda raw, ids, h, t: (None, [(0, 1)], sentinel))
    try:
        torch = pytest.importorskip("torch")
        ids = torch.tensor([[12]])
        for raw in ("甲", "乙"):
            mentions = []
            with pytest.raises(RuntimeError, match="fixture"):
                with capture_lamp_object(raw, None, mentions):
                    purpose_collector.get()(sentinel, ids)
                    raise RuntimeError("fixture")
            assert purpose_collector.get() is prior
            assert mentions == [(raw, [(0, 1)], sentinel)]
        assert seen == [(sentinel, ids), (sentinel, ids)]
    finally:
        purpose_collector.reset(token)


@pytest.mark.parametrize("direction", ["turn_on", "turn_off"])
def test_power_only_abstains_when_object_projection_marks_feature(monkeypatch, direction):
    import numpy as np

    proposal = {**ADVICE, "target": "灯一", "action": direction}
    del proposal["room_backlight"]
    raw = "走廊灯1那个设置"
    mentions = [(raw, [(i, i+1) for i in range(len(raw))], np.ones((len(raw), 4)))]
    for value in (-1.0, 1.0):
        monkeypatch.setattr("home_power_speech_probe.margins", lambda *_: [value, value, value])
        result = review_lamp_object(proposal, raw, DEVICES, mentions, object())
        if value > 0:
            assert result["target"] is None and result["action"] == "clarify"
        else:
            assert result is proposal
    with pytest.raises(ValueError):
        review_lamp_object(proposal, raw + "其他", DEVICES, mentions, object())
