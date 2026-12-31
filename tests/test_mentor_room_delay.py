"""Synthetic reviewer boundaries. No model socket, cloud or device access."""

import json

import pytest

from ldm.mentor import room_delay as rd
from ldm.mentor.privacy import Plan, Rejected, Step


def _check(text, *, companion=False, wrong=None, op="delay_off", timeline=False):
    def complete(_prompt, source, schema, _limit):
        key = schema["required"][0]
        if key == "用途":
            fields = schema["properties"]
            answer = {"用途": "单次等待", "时长": fields["时长"]["enum"][0], "射灯": "延时关闭"}
            if companion:
                answer["灯带2"] = "保持"
            if wrong == "duplicate":
                return '{"用途":"单次等待","用途":"单次等待"}'
            if wrong == "role":
                answer["射灯"] = "延时打开"
            if wrong == "duration":
                answer["时长"] = "无"
            if wrong == "scope":
                answer["灯带2"] = "不确定"
            assert json.loads(source)["原话"] == text
        elif key == "地点":
            answer = {"地点": "待核实" if wrong == "place" else "默认"}
        elif key == "时间关系":
            assert not timeline
            data = json.loads(source)
            assert data["时长前文"] + data["时长"] + data["时长后文"] == text
            answer = {
                "时间关系": "期限" if wrong == "deadline" else "等待",
                "前置动作": "有" if wrong == "prior" else "无",
            }
        elif key == "静等后才做一次":
            assert timeline
            assert json.loads(source) == {"原话": text, "时长": "五秒"}
            answer = {
                "静等后才做一次": "少做操作" if wrong == "prior" else "没有少做",
                "时长用途": {"deadline": "期限", "length": "持续", "unknown": "其他"}.get(wrong, "等足"),
            }
        elif key == "起点":
            answer = {
                "起点": "另有起点" if wrong == "anchor" else "现在",
                "变化": "多次" if wrong == "sequence" else "一次",
                "范围": "还有其他要求" if wrong == "extra" else "只有点名灯",
            }
        elif key == "前提原文":
            answer = {"前提原文": "无", "判断": "需核实" if wrong == "condition" else "无前提"}
        else:
            assert key == "类别"
            answer = {"类别": "讨论" if wrong == "purpose" else "实际"}
        return json.dumps(answer, ensure_ascii=False)

    def project(payload):
        assert payload["local_review"] is True
        assert "射灯" not in payload["instruction"] and "灯带2" not in payload["instruction"]
        assert len(payload["values"]) == 1
        target, *held = payload["targets"]
        if wrong == "swap":
            target, held = held[0], [target]
        return json.dumps(
            {
                "request_id": "old" if wrong == "id" else payload["request_id"],
                "steps": [
                    dict(target=target, action=op, value=None if op == "off" else payload["values"][0])
                ],
                "preserve": [] if wrong == "omit" else held,
            }
        )

    return rd._resolve(text, complete=complete, project=project, timeline=timeline)


@pytest.mark.parametrize("wrong", [None, "prior", "deadline", "length", "unknown", "anchor", "role", "extra"])
def test_wait_for_full_duration(wrong):
    result = _check("我到了，过五秒关射灯", wrong=wrong, timeline=True)
    if wrong:
        assert result is None
    else:
        assert result == Plan((Step(rd.nine_wire.LAMPS["射灯"], "delay_off", 5),))


@pytest.mark.parametrize(("delay", "seconds"), [("半分钟", 30), ("2分钟", 120), ("三十秒", 30), ("9秒", 9)])
@pytest.mark.parametrize("companion", [True, False])
def test_bound_delay_and_companion(delay, seconds, companion):
    text = f"过{delay}关射灯" + ("，灯带2别动" if companion else "")
    plan = _check(text, companion=companion)
    assert plan == Plan(
        (Step(rd.nine_wire.LAMPS["射灯"], "delay_off", seconds),),
        frozenset([rd.nine_wire.LAMPS["灯带2"]]) if companion else frozenset(),
    )
    assert (
        rd.render(plan)
        == f"计划在 {seconds} 秒后关闭射灯"
        + ("，灯带2保持不变" if companion else "")
        + "。本次仅预览，未开始计时。"
    )


@pytest.mark.parametrize(
    "wrong",
    [
        "place",
        "condition",
        "extra",
        "role",
        "scope",
        "purpose",
        "duration",
        "swap",
        "anchor",
        "sequence",
        "deadline",
        "prior",
    ],
)
def test_no_partial_or_disputed_plan(wrong):
    assert _check("过九秒关射灯，灯带2不动", companion=True, wrong=wrong) is None


@pytest.mark.parametrize("wrong", ["id", "omit", "duplicate"])
def test_no_incomplete_or_stale_result(wrong):
    with pytest.raises(ValueError):
        _check("过九秒关射灯，灯带2不动", companion=True, wrong=wrong)


def test_no_downgrade_to_immediate_action():
    with pytest.raises(Rejected):
        _check("过九秒关射灯", op="off")


@pytest.mark.parametrize(
    "text",
    [
        "等五秒关闭没登记的灯",
        "射灯关掉",
        "等5秒关射灯再过5秒开",
        "关射灯，亮度20%",
        "等十秒再关射灯，打开窗帘1",
        "茶室的射灯五分钟后关",
        "灯带110秒后打开",
        "关射灯，等90秒进入下班离场",
        "两分钟后关灯带1、灯带2、射灯",
        "射灯过0秒后关",
        "射灯过0.5秒后关",
        "过一百秒关射灯",
        "过86401秒关射灯",
        "等二三秒关射灯",
    ],
)
def test_unsupported_parameter_or_scope_never_calls_teacher(text, monkeypatch):
    def fail(*args):
        pytest.fail("not eligible")

    monkeypatch.setattr(rd.local_teacher, "_complete", fail)
    monkeypatch.setattr(rd, "_projected", fail)
    assert rd.resolve(text) is None


def test_offline_teacher(monkeypatch):
    def unavailable(*args):
        raise OSError("private provider error")

    monkeypatch.setattr(rd.local_teacher, "_complete", unavailable)
    assert rd.resolve("20秒后开射灯") is None
