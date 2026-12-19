import json
import sys
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import home_decision_provider as provider
import pytest
from home_room_request_purpose import select_purpose_action
from home_room_selection import ROOM_INVENTORY, indexed_read_inputs, room_state, select_room_action

RAW = "  请问卧室灯是否还开着？  "
ROOM = {
    "observed_at": "2026-12-01T00:00:00+00:00",
    "devices": [
        dict(label="甲", product_type=3, display_name="卧室灯", demo_lamp=True, online=True, state={"power": False}),
        dict(label="乙", product_type=13, online=True, state={"channel_power": {"1": None}, "backlight_on": True}),
        dict(label="丙", product_type=3, online=False, state={"power": True}),
        dict(label="丁", product_type=3, online=None, state={}),
    ],
}


def test_indexed_read_roundtrip_retains_optional_fields_and_order():
    state = {**room_state(ROOM)[0], "用户原话": RAW}
    original = deepcopy(state)
    encoded = json.loads(json.dumps(indexed_read_inputs(state)))
    columns = encoded["字段表（设备首项为从0开始的表号）"]
    assert len(columns) == 3
    assert list(encoded["设备"]) == list(state["设备"])
    for name, (index, *values) in encoded["设备"].items():
        assert list(zip(columns[index], values, strict=True)) == list(state["设备"][name].items())
    assert encoded["设备"]["丙"][1:] == ["色温灯", False, None, None, None]
    assert "各类型能力" not in encoded
    for key in ("网关读取时间", "说明", "用户原话"):
        assert encoded[key] == state[key]
    assert state == original


@pytest.mark.parametrize(("first", "expected"), [
    ([.95, 0, 0, 0, 0, .05], ("甲", 3)),
    ([.94, 0, 0, 0, 0, .06], (None, 10)),
    ([.50, .50, 0, 0, 0, 0], (None, 10)),
    ([0, 0, 0, 0, 1, 0], (ROOM_INVENTORY, 3)),
])
def test_only_uncertain_reads_repeat_original_ballot(monkeypatch, first, expected):
    scorer = object.__new__(provider.Scorer)
    scorer.engine = SimpleNamespace(template=SimpleNamespace(truncation_strategy="previous"))
    score = Mock(side_effect=[dict(probabilities=first, latency_ms=3),
                              dict(probabilities=[0, 0, 0, 0, 0, 1], latency_ms=7)])
    monkeypatch.setitem(sys.modules, "home_target_score", SimpleNamespace(score_options=score))
    state = {**room_state(ROOM)[0], "用户原话": RAW}
    actions = [*state["设备"], ROOM_INVENTORY, None]
    assert scorer.choose(state, "q", actions, require_full_input=True, indexed_read=True) == expected
    assert score.call_count == (2 if expected[1] == 10 else 1)
    assert score.call_args_list[0].args == (scorer.engine, indexed_read_inputs(state), "q")
    if score.call_count == 2:
        assert score.call_args_list[1].args == (scorer.engine, state, "q")
    assert scorer.engine.template.truncation_strategy == "previous"


def test_no_action_choice_or_malformed_scores_on_fast_path(monkeypatch):
    scorer = object.__new__(provider.Scorer)
    scorer.engine = SimpleNamespace(template=SimpleNamespace(truncation_strategy="previous"))
    score = Mock(return_value=dict(probabilities=[.999, .1, 0, 0, 0, 0], latency_ms=5))
    monkeypatch.setitem(sys.modules, "home_target_score", SimpleNamespace(score_options=score))
    state = {**room_state(ROOM)[0], "用户原话": RAW}
    with pytest.raises(ValueError, match="read-only"):
        scorer.choose(state, "q", ["turn_on"], require_full_input=True, indexed_read=True)
    with pytest.raises(ValueError, match="direct read"):
        select_room_action(RAW, ROOM, score, indexed_read=True)
    score.assert_not_called()
    with pytest.raises(ValueError, match="invalid scores"):
        scorer.choose(state, "q", [*state["设备"], ROOM_INVENTORY, None], require_full_input=True,
                      indexed_read=True)
    assert scorer.engine.template.truncation_strategy == "previous"
    score.assert_called_once()


def test_only_the_first_read_vote_uses_indexed_rows():
    choose = Mock(side_effect=[("乙", 3), ("backlight", 5)])
    select_purpose_action(RAW, ROOM, [], None, choose, choose_purpose=Mock(return_value=("read", 2)),
                          score_reads_together=True, indexed_reads=True)
    assert [call.kwargs for call in choose.call_args_list] == [{"indexed_read": True}, {}]
    assert choose.call_args_list[0].args[0]["用户原话"] == RAW
    assert choose.call_args_list[1].args[0]["员工原话"] == RAW


def test_operate_purpose_keeps_identical_input_and_scoring_options(monkeypatch):
    import home_room_request_purpose as purpose

    original = Mock(return_value={"target": "甲", "action": "turn_on", "inference_ms": 6})
    monkeypatch.setattr(purpose, "select_room_action", original)
    intent = Mock(return_value=("operate", 3))
    choose = Mock(side_effect=AssertionError("No additional vote before the ordinary control path"))
    results = [select_purpose_action("开一下卧室灯", ROOM, [], None, choose, choose_purpose=intent,
                                     score_reads_together=True, indexed_reads=enabled)
               for enabled in (False, True)]
    assert results[0] == results[1]
    assert len(original.call_args_list) == 2
    assert original.call_args_list[0] == original.call_args_list[1]
    assert not original.call_args.kwargs.get("indexed_read")


def test_tied_full_fallback_stays_ambiguous_and_charges_both_passes(monkeypatch):
    scorer = object.__new__(provider.Scorer)
    scorer.engine = SimpleNamespace(template=SimpleNamespace(truncation_strategy="previous"))
    score = Mock(side_effect=[dict(probabilities=[.6, .4, 0, 0, 0, 0], latency_ms=3),
                              dict(probabilities=[.5, .5, 0, 0, 0, 0], latency_ms=7)])
    monkeypatch.setitem(sys.modules, "home_target_score", SimpleNamespace(score_options=score))
    state = {**room_state(ROOM)[0], "用户原话": RAW}
    with pytest.raises(provider.TiedDecision) as error:
        scorer.choose(state, "q", [*state["设备"], ROOM_INVENTORY, None], require_full_input=True,
                      indexed_read=True)
    assert error.value.elapsed_ms == 10
    assert score.call_count == 2
    assert scorer.engine.template.truncation_strategy == "previous"
