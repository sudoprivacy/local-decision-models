"""Keep whitespace-only compaction confined to the direct inventory read vote."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import home_decision_worker as worker
import pytest
from home_room_request_purpose import select_purpose_action
from home_room_selection import select_room_action
from home_target_score import _read_request

RAW = '  请查 "灯  带" 的状态，保留  , :  空格。\n'
ROOM = {"observed_at": "2026-12-19T10:00:00Z", "devices": [
    {"label": "面板", "product_type": 13, "online": True, "state": {"channel_power": {"2": True}}},
    {"label": "灯", "product_type": 3, "online": True, "state": {"power": False}},
]}


def test_same_json_and_order_without_changing_strings_or_options():
    state = {"设备": ROOM, "未知": None, "用户原话": RAW}
    old = json.dumps(state, ensure_ascii=False, allow_nan=False)
    request = {"messages": [{"role": "user", "content": old}], "options": [["b", "a"]]}
    new = _read_request(request, state)
    content = new["messages"][0]["content"]
    assert json.loads(content) == state
    assert list(json.loads(content)) == list(state)
    assert len(content) < len(old)
    assert request["messages"][0]["content"] == old
    assert new["options"] == request["options"]


def test_typed_layout_preserves_spelling_of_every_string_and_container():
    state = {"灯": {"名称": '灯, "一"', "电源": False, "值": 12, "未知": None},
             "候选": ["x", "y"], "用户原话": RAW}
    old = json.dumps(state, ensure_ascii=False)
    request = {"messages": [{"role": "user", "content": old}], "options": ["x", "y"]}
    content = _read_request(request, state, typed=True)["messages"][0]["content"]
    assert content == ('{"灯": {"名称": "灯, \\"一\\"","电源":false,"值":12,"未知":null},'
                       '"候选": ["x", "y"],"用户原话": ' + json.dumps(RAW, ensure_ascii=False) + "}")
    assert json.loads(content) == state
    assert request["messages"][0]["content"] == old
    assert _read_request(request, {"changed": True}, typed=True) is request


def test_room_boundary_keeps_device_order_and_original_spelling():
    state = {"网关读取时间": "now", "设备": {
        "灯  带": {"名称": "带, 一", "在线": True, "值": None},
        "面板": {"通道": {"2": False, "1": True}, "值": 0},
    }, "说明": "a, b", "用户原话": RAW}
    original = json.dumps(state, ensure_ascii=False)
    request = {"messages": [{"role": "user", "content": original}]}
    content = _read_request(request, state, typed=True)["messages"][0]["content"]
    assert content == ('{"网关读取时间": "now", "设备": {"灯  带": {"名称": "带, 一","在线":true,"值":null}, '
                       '"面板": {"通道": {"2":false,"1":true},"值":0}}, "说明": "a, b", "用户原话": '
                       + json.dumps(RAW, ensure_ascii=False) + "}")
    assert json.dumps(json.loads(content), ensure_ascii=False) == original
    assert len(content) < len(original)


def test_typed_read_missing_target_stays_a_clarification_with_no_extra_vote():
    choose = Mock(return_value=(None, 5))
    result = select_purpose_action(
        RAW, ROOM, [], None, choose, choose_purpose=Mock(return_value=("read", 3)),
        score_reads_together=True, dense_read_json="typed",
    )
    assert result == {"target": None, "action": "clarify", "inference_ms": 8}
    choose.assert_called_once()
    assert choose.call_args.kwargs == {"dense_read_json": "typed"}


@pytest.mark.parametrize("messages", [
    [], [{"role": "user", "content": "new prefix {}"}], [{"role": "system", "content": "{}"}],
    [{"role": "user", "content": "{}"}, {"role": "assistant", "content": "{}"}],
])
def test_changed_prompt_contract_is_never_rewritten(messages):
    request = {"messages": messages}
    assert _read_request(request, {}) is request


@pytest.mark.parametrize("enabled", [False, True, "typed", "flat", "records"])
def test_only_direct_read_gets_the_flag(enabled):
    intent = Mock(return_value=("read", 1))
    choose = Mock(side_effect=[("面板", 2), ("2", 3)])
    result = select_purpose_action(
        RAW, ROOM, [], None, choose, choose_purpose=intent, score_reads_together=True, dense_read_json=enabled,
    )
    assert result["action"] == "read" and result["channel"] == 2
    assert not intent.call_args.kwargs
    first, second = choose.call_args_list
    assert first.kwargs == ({"dense_read_json": enabled} if enabled else {})
    assert first.args[0]["用户原话"] == RAW
    assert not second.kwargs
    assert second.args[0]["员工原话"] == RAW


def test_operate_preserves_original_model_questions_and_never_sets_read_layout():
    def run(layout):
        votes = Mock(side_effect=[("灯", 7), ("turn_on", 11)])
        intent = Mock(return_value=("operate", 2))
        result = select_purpose_action(
            "帮我开个灯", ROOM, [], None, votes, choose_purpose=intent,
            score_reads_together=True, dense_read_json=layout,
        )
        assert result["action"] == "turn_on" and result["target"] == "灯"
        assert votes.call_count == 2
        assert all("dense_read_json" not in call.kwargs for call in votes.call_args_list)
        return result, votes.call_args_list, intent.call_args_list

    assert run("typed") == run(False)
    assert run("flat") == run(False)
    assert run("records") == run(False)


def test_record_layout_matches_isolated_room_vote():
    state = {"设备": {"面板 1": {"名称": "一, 二", "触点": {"2": True, "1": False}, "读数": None},
                    "筒灯": {"亮度": 50, "在线": True}}, "各类型能力": {"灯": ["状态", "查询"]},
             "用户原话": RAW}
    old = json.dumps(state, ensure_ascii=False)
    request = {"messages": [{"role": "user", "content": old}], "options": ["b", "a"]}
    new = _read_request(request, state, records=True)
    content = new["messages"][0]["content"]
    assert content == ('{"设备": {"面板 1":{"名称": "一, 二","触点": {"2":true,"1":false},"读数":null},'
                       '"筒灯":{"亮度":50,"在线":true}}, "各类型能力": {"灯":["状态","查询"]}, "用户原话": '
                       + json.dumps(RAW, ensure_ascii=False) + "}")
    assert json.dumps(json.loads(content), ensure_ascii=False) == old
    assert new["options"] == ["b", "a"] and request["messages"][0]["content"] == old
    assert _read_request(request, {"changed": True}, records=True) is request
    bad = {"设备": {"灯": {1: "invalid"}}}
    with pytest.raises(ValueError):
        _read_request({"messages": [{"role": "user", "content": json.dumps(bad, ensure_ascii=False)}]},
                      bad, records=True)


def test_flat_vote_preserves_channel_maps_and_all_utterance_whitespace():
    state = {"设备": {"灯  1": {"名称": "a  b", "在线": True, "灯光": None},
                    "双键": {"名称": "a  b", "在线": True, "通道": {"2": False, "1": True}}},
             "各类型能力": {"灯": ["查  询", "开"]}, "用户原话": RAW}
    old = json.dumps(state, ensure_ascii=False)
    request = {"messages": [{"role": "user", "content": old}], "options": ["b", "a"]}
    new = _read_request(request, state, flat=True)
    text = new["messages"][0]["content"]
    assert text == old.replace('", "在线": true, "灯光": null', '","在线":true,"灯光":null')
    assert len(text) < len(old)
    assert json.dumps(json.loads(text), ensure_ascii=False) == old
    assert new["options"] == ["b", "a"] and request["messages"][0]["content"] == old
    assert _read_request(request, {"changed": True}, flat=True) is request


def test_dense_mode_rejects_non_read_and_table_paths():
    choose = Mock()
    with pytest.raises(ValueError):
        select_room_action(RAW, ROOM, choose, panel_purpose="operate", dense_read_json=True)
    with pytest.raises(ValueError):
        select_room_action(RAW, ROOM, choose, include_inventory=True, panel_purpose="read",
                           direct_read_target=True, compact_read=True, dense_read_json=True)
    choose.assert_not_called()


@pytest.mark.parametrize("reuse", [True, False])
def test_worker_mounts_only_opted_in_modules_read_only(tmp_path, monkeypatch, reuse):
    monkeypatch.setattr(worker, "os", SimpleNamespace(getuid=lambda: 10, getgid=lambda: 20))
    profile = dict(fixture="fixture", inference="inference", image="test", row_id="row",
                   room_history_package="room-v4-" + "0" * 64, curtain_adapter="intent", member_adapter="member",
                   score_room_reads_together=True, room_selection=True, reuse_room_prefix=reuse,
                   prefill_graph=True, choice_readout=True, last_token_readout=True)

    def launch(**opts):
        (tmp_path / "worker.json").write_text(json.dumps({**profile, **opts}), encoding="utf-8")
        return worker.build_argv(tmp_path)

    assert launch() == launch(dense_read_json=False)
    assert launch() == launch(typed_read_json=False)
    assert launch() == launch(flat_read_json=False)
    assert launch() == launch(record_read_json=False)
    assert "--dense-read-json" not in launch()
    args = launch(dense_read_json=True)
    assert ["--typed-read-json" if s == "--dense-read-json" else s for s in args] == launch(typed_read_json=True)
    assert ["--flat-read-json" if s == "--dense-read-json" else s for s in args] == launch(flat_read_json=True)
    assert ["--record-read-json" if s == "--dense-read-json" else s for s in args] == launch(record_read_json=True)
    for opts in ({"flat_read_json": True}, {"score_room_reads_together": False}, {"record_read_json": 1}):
        with pytest.raises(ValueError):
            launch(**{"record_read_json": True, **opts})
    with pytest.raises(ValueError):
        launch(typed_read_json=True, flat_read_json=True)
    with pytest.raises(ValueError):
        launch(flat_read_json="yes")
    with pytest.raises(ValueError):
        launch(flat_read_json=True, score_room_reads_together=False)
    with pytest.raises(ValueError):
        launch(typed_read_json=True, dense_read_json=True)
    with pytest.raises(ValueError):
        launch(typed_read_json=1)
    with pytest.raises(ValueError):
        launch(typed_read_json=True, score_room_reads_together=False)
    assert args.count("--dense-read-json") == 1
    for name in ("home_room_request_purpose", "home_target_score", "home_room_selection"):
        assert args.count(f"type=bind,src={tmp_path / (name + '.py')},dst=/app/{name}.py,readonly") == 1
    with pytest.raises(ValueError):
        launch(dense_read_json="yes")
    with pytest.raises(ValueError):
        launch(dense_read_json=True, score_room_reads_together=False)


@pytest.mark.parametrize("second", [None, "灯"])
@pytest.mark.parametrize("layout", [True, "records"])
def test_missing_target_rechecks_original_once_and_accounts_for_both_votes(second, layout):
    vote = Mock(side_effect=[(None, 7), (second, 11)])
    answer = select_purpose_action(
        RAW, ROOM, [], None, vote, choose_purpose=Mock(return_value=("read", 3)),
        score_reads_together=True, dense_read_json=layout,
    )
    assert answer["target"] == second
    assert answer["action"] == ("read" if second else "clarify")
    assert answer["inference_ms"] == 21
    first, retry = vote.call_args_list
    assert first.kwargs == {"dense_read_json": layout} and not retry.kwargs
    assert first.args == retry.args
    assert first.args[0] is retry.args[0]
