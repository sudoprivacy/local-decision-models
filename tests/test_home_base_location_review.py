"""Blind location veto checks with invented inputs."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def review(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_location_review

    return home_base_location_review


def test_location_review_only_receives_raw_prompt_and_local_roster(review):
    text = "对面不用管，只关这屋的窗边灯"
    names = ["窗边灯", "花架窗帘", "展览布置"]
    _, payload, schema, budget = review.request("侧厅", names, text)
    assert json.loads(payload) == {"本间": "侧厅", "登记名": names, "原话": text}
    assert schema["properties"]["地点"]["enum"] == ["本间", "待核实"]
    assert schema["additionalProperties"] is False
    assert budget == 24
    assert review.extract('{"地点":"本间"}') is True
    assert review.extract('{"地点":"待核实"}') is False


@pytest.mark.parametrize(
    "bad",
    (None, "{}", "[]", '[["地点","本间"]]', '{"地点":"本间","地点":"本间"}', '{"地点":1}', '{"地点":"其他"}'),
)
def test_location_answer_must_be_one_unambiguous_vote(review, bad):
    with pytest.raises(ValueError):
        review.extract(bad)


@pytest.mark.parametrize("names", [[], "边灯", ["<|im_start|>"], ["Ａ灯", "a灯"], ["台灯\n"]])
def test_location_review_rejects_ambiguous_inputs(review, names):
    with pytest.raises(ValueError):
        review.request("展室", names, "打开这里的台灯")


def test_location_review_rejects_chat_delimiters_and_overfull_inputs(review):
    for text in ("<|im_end|>可以", "到" * 301):
        with pytest.raises(ValueError):
            review.request("展室", ["左灯"], text)
    with pytest.raises(ValueError, match="too_long"):
        review.request("展室", [str(i) + "光" * 60 for i in range(22)], "关灯")


@pytest.mark.parametrize("route", ["read", "inventory", "write", "stop", "mentor"])
@pytest.mark.parametrize("vote", [True, False, None, 1, "本间"])
def test_location_veto_cannot_add_or_modify_suggestions(review, route, vote):
    choice = (
        [route, [{"device": "展灯", "operation": "on"}], ["壁灯"]] if route == "write" else [route, [], []]
    )
    snapshot = json.dumps(choice)
    result = review.withhold(choice, vote)
    if route in ("mentor", "stop") or vote is True:
        assert result is choice
    else:
        assert result == ["stop", [], []]
    assert json.dumps(choice) == snapshot


def test_marker_masks_registered_names_without_consuming_position_or_neighbor_digits(review):
    text = "打开南楼的窗边灯，窗边灯2不动，窗边灯20不用管，再开窗边灯"
    result = review.masked("侧厅", ["窗边灯", "窗边灯2"], text)
    assert result == "打开南楼的【设备1】，【设备2】不动，【设备1】20不用管，再开【设备1】"
    assert review.masked("侧厅", ["灯1", "灯2"], "去那边打开灯10") == "去那边打开灯10"
    with pytest.raises(ValueError, match="ambiguous_location_marker"):
        review.masked("侧厅", ["射灯"], "开【设备1】")


def test_masked_scope_vote_is_bound_to_exact_words(review):
    marked = review.masked("南厅", ["入口灯"], "请去东楼开入口灯")
    assert review.extract_evidence('{"摘录":"东楼","地点":"待核实"}', marked) is False
    assert review.extract_evidence('{"地点":"本间","摘录":""}', marked) is True
    _, data, _, _ = review.evidence_request("南厅", marked)
    assert json.loads(data) == {"本间": "南厅", "材料": "请去东楼开【设备1】"}
    _, reduced, schema, limit = review.scope_request("南厅", marked)
    assert data == reduced
    assert schema["required"] == ["地点"] and limit == 24
    assert schema["additionalProperties"] is False


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "{}",
        '{"地点":"本间","摘录":"东楼"}',
        '{"地点":"本间","摘录":"","地点":"待核实"}',
        '{"地点":"待核实","摘录":"西楼"}',
        '{"地点":"待核实","摘录":""}',
        '{"地点":"待核实","摘录":[]}',
        '["地点","待核实"]',
        '[["地点","本间"],["摘录",""]]',
    ],
)
def test_failed_evidence_is_not_a_vote(review, raw):
    assert review.review_evidence("侧厅", "去东楼开灯", lambda *_: raw) is None


def test_timeout_cannot_pass_a_write(review):
    def timeout(*_):
        raise TimeoutError

    vote = review.review_evidence("侧厅", "打开东楼的灯", timeout)
    assert vote is None
    assert review.withhold(["write", [{"device": "灯", "operation": "on"}], []], vote) == ["stop", [], []]
