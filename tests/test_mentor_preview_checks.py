"""Exercise the same non-executing plan checks used by the office trial."""

import json

import pytest

from ldm.mentor import native_power, nine_wire, office_preview, preview_checks

TEXT = "灯带2和筒灯"
REQUEST = dict(schema=native_power.SCHEMA, text=TEXT, request_id="e" * 32, synthetic_preview=True)


def candidate(actions, keep=()):
    return {
        "步骤": [{"设备": name, "动作": action, "值": value} for (name, action, value) in actions],
        "保持原状": list(keep),
    }


def render(monkeypatch, plan, *, checked=False, where="默认", category="开关", companion="原样", broken=None):
    observed = []

    def fake_complete(system, source, schema, limit):
        (key,) = schema["required"]
        assert TEXT in source
        observed.append(key)
        if key == broken:
            return '{"地点":"默认","地点":"默认"}'
        if key == "地点":
            assert system.endswith(preview_checks.LOCATION_CONTEXT)
            return json.dumps({key: where})
        if key == "类别":
            return json.dumps(
                {key: companion if system == preview_checks.PROMPTS["OTHER_LAMP"] else category}
            )
        assert key == "对筒灯的要求"
        return json.dumps({key: companion})

    def synthetic(text, *, probe):
        assert text == TEXT
        return {
            "云端调用": False,
            "实物写入": False,
            "路径": "本地 9B",
            "计划": plan,
            "结果": "power_conflict",
            "总耗时毫秒": 0,
            "单灯复核": checked,
        }

    monkeypatch.setattr(office_preview.local_teacher, "_complete", fake_complete)
    monkeypatch.setattr(office_preview.web, "guarded_preview", synthetic)
    packet = office_preview.synthetic_response(REQUEST)
    assert packet["cloud"] is packet["scheduled"] is packet["executed"] is False
    assert "review" not in packet and "evidence" not in packet
    return packet["message"].split("\n\n")[1], observed


@pytest.mark.parametrize(
    "actions",
    [
        [("灯带2", "on", None), ("筒灯", "off", None)],
        [("灯带2", "bright", 70), ("筒灯", "off", None)],
        [("灯带2", "bright", 70), ("筒灯", "bright", 25)],
        [("灯带2", "bright", 70)],
        [("灯带2", "read", None)],
        [("灯带2", "delay_on", 5)],
        [("筒灯", "delay_off", 40), ("灯带2", "delay_on", 40)],
    ],
)
def test_location_can_veto_every_previously_unchecked_kind(monkeypatch, actions):
    body, seen = render(monkeypatch, candidate(actions), where="待核实")
    assert "请说明是哪间房" in body
    assert seen.count("地点") == 1
    assert "灯带2" not in body and "筒灯" not in body


def test_never_treat_a_broken_review_as_a_pass(monkeypatch):
    body, _ = render(monkeypatch, candidate([("灯带2", "on", None), ("筒灯", "off", None)]), broken="地点")
    assert "没有返回有效结果" in body


@pytest.mark.parametrize("where", ["默认", "本间"])
def test_effect_veto_preserves_the_complete_or_stop_contract(monkeypatch, where):
    plan = candidate([("灯带2", "bright", 45), ("筒灯", "off", None)])
    body, _ = render(monkeypatch, plan, where=where, category="百分比")
    assert body == "把灯带2亮度调到 45%，关闭筒灯。"
    refused, _ = render(monkeypatch, plan, where=where, category="其他")
    assert "漏掉其他要求" in refused and "45%" not in refused


@pytest.mark.parametrize(
    "action,amount,ok,bad",
    [("bright", 45, "保留", "开关"), ("on", None, "原样", "要开"), ("off", None, "原样", "不明")],
)
def test_never_replace_a_missed_companion_goal_or_repeat_a_place_check(monkeypatch, action, amount, ok, bad):
    plan = candidate([("灯带2", action, amount)], ["筒灯"])
    body, seen = render(monkeypatch, plan, checked=action != "bright", companion=ok)
    assert body.endswith("筒灯保持不变。")
    assert seen.count("地点") == int(action == "bright")
    refused, _ = render(monkeypatch, plan, checked=action != "bright", companion=bad)
    assert "请明确它的目标状态" in refused and "灯带2" not in refused


@pytest.mark.parametrize("plan", [None, {"步骤": [], "保持原状": ["筒灯", "灯带2"]}])
def test_an_existing_stop_gets_no_extra_model_calls(monkeypatch, plan):
    _, seen = render(monkeypatch, plan)
    assert seen == []


@pytest.mark.parametrize("where,visible", [("本间", True), ("待核实", False)])
def test_full_synthetic_exchange_checks_the_original_sentence_after_alias_restore(
    monkeypatch, where, visible
):
    text = "打开灯带2，关闭筒灯"
    seen = []

    def probe(kind, data):
        seen.append(kind)
        if kind == "nine":
            assert data == text
            return dict(
                model="home-decision-9b",
                executed=False,
                elapsed_ms=2,
                result=dict(action="clarify", target="clarify"),
            )
        if kind == "teacher":
            assert data["local_review"] is True and "筒灯" not in data["instruction"]
            steps = [
                dict(target=t, action=a, value=None)
                for t, a in zip(data["targets"], ("on", "off"), strict=True)
            ]
            return json.dumps(dict(request_id=data["request_id"], steps=steps, preserve=[]))
        assert kind == "preview_check"
        raw, plan, place_already_checked = data
        assert raw == text and not place_already_checked
        assert plan == candidate([("灯带2", "on", None), ("筒灯", "off", None)])
        return office_preview._probe(kind, data)

    def local(system, source, schema, limit):
        assert text in source
        if "地点" in schema["properties"]:
            return json.dumps({"地点": where})
        assert schema["required"] == ["类别"]
        return json.dumps({"类别": "开关"})

    monkeypatch.setattr(office_preview.local_teacher, "_complete", local)
    answer = office_preview.synthetic_response(REQUEST | {"text": text}, probe=probe)
    assert seen == ["nine", "teacher", "preview_check"]
    assert ("打开灯带2，关闭筒灯" in answer["message"]) is visible
    assert ("请说明是哪间房" in answer["message"]) is not visible
    assert answer["executed"] is answer["scheduled"] is answer["cloud"] is False


def test_9b_read_is_checked_even_without_a_teacher_call():
    def probe(kind, data):
        if kind == "nine":
            return dict(
                model="home-decision-9b",
                executed=False,
                elapsed_ms=2,
                result=dict(action="read", target=nine_wire.LAMPS["筒灯"]),
            )
        assert kind == "preview_check"
        assert data[1] == candidate([("筒灯", "read", None)])
        raise OSError("not available")

    answer = office_preview.synthetic_response(REQUEST | {"text": "筒灯的状态"}, probe=probe)
    assert "没有返回有效结果" in answer["message"]
    assert "查看" not in answer["message"]
