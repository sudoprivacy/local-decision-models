"""Contract tests for the synthetic-room employee preview. No model or gateway calls."""

import importlib.util
import io
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from ldm.mentor import local_teacher as teacher
from ldm.mentor.nine_wire import MODEL
from ldm.mentor.preview import preview
from ldm.mentor.privacy import Context, Rejected, project
from ldm.mentor.web import guarded_preview, render


def receipt(action, **fields):
    return dict(model=MODEL, executed=False, result=dict(action=action, **fields), elapsed_ms=5)


@pytest.mark.parametrize(
    "review,accepted",
    [(None, False), ({"target": "灯带1", "power": False}, False), ({"target": "灯带1", "power": True}, True)],
)
def test_synthetic_web_screens_before_external_comparison(review, accepted):
    from ldm.mentor.comparison import compare_turn, render_comparison
    from ldm.mentor.nine_wire import LAMPS

    text = "打开灯带1" if accepted else "打开灯带1，顺便开风扇"
    calls = []

    def probe(kind, data):
        assert data == text
        calls.append(kind)
        if kind == "nine":
            return receipt("turn_on", target="色温灯1")
        assert kind == "power_check"
        return review

    def disallow():
        pytest.fail("must not egress")

    ctx = Context("actor", "session", "lab", LAMPS, True, False)
    out = compare_turn(
        text, probe=probe, context=lambda: ctx, adapter=None, start_gate=disallow, plan_local=guarded_preview
    )
    assert calls == ["nine", "power_check"]
    assert (out["plan"] is not None) == accepted
    display = render_comparison(out)
    assert ("打开灯带1" in display) == accepted
    assert ("无法确认一次开关" in display) == (not accepted)
    assert "30B 单灯复核" in display


def test_other_room_never_uses_local_namesake_or_external_fallback():
    from ldm.mentor.comparison import compare_turn, render_comparison
    from ldm.mentor.nine_wire import LAMPS

    def probe(kind, _):
        if kind == "nine":
            return receipt("turn_on", target="色温灯1")
        assert kind == "power_check"
        return {"reason": "unknown_location"}

    ctx = Context("actor", "session", "lab", LAMPS, True, False)
    result = compare_turn(
        "给另一间的灯带1通电",
        probe=probe,
        context=lambda: ctx,
        adapter=None,
        start_gate=lambda: pytest.fail("must not egress"),
        plan_local=guarded_preview,
    )
    assert result["plan"] is None and result["reason"] == "unknown_location"
    answer = render_comparison(result)
    assert "无法确认你指的是当前房间的灯" in answer and "打开灯带1" not in answer


def test_no_power_vote_for_a_read_and_no_automatic_fallback_if_review_fails():
    def probe(kind, data):
        if kind == "nine":
            return receipt("read" if data == "查筒灯" else "turn_on", target="色温灯2")
        assert kind == "power_check" and data == "开筒灯"
        raise OSError("test only")

    reading = guarded_preview("查筒灯", probe=probe)
    assert "查看筒灯" in render(reading) and "单灯复核" not in render(reading)
    failed = guarded_preview("开筒灯", probe=probe)
    assert failed["计划"] is None and failed["结果"] == "local_review_failed"
    assert "test only" not in render(failed)


def test_group_coverage_alone_cannot_override_a_preserved_target(monkeypatch):
    calls = []

    def probe(kind, data):
        calls.append(kind)
        if kind == "nine":
            return receipt("turn_off", target="group", members=["色温灯4", "色温灯1"])
        a, b = "灯A", "灯B"
        assert data["local_review"] is True
        monkeypatch.setattr(teacher, "_complete", lambda *_: json.dumps({a: "立即关闭", b: "保持不变"}))
        return teacher.suggest(data)

    result = preview("关掉射灯，灯带1保持原样", probe=probe)
    assert calls == ["nine", "teacher"]
    assert result["计划"] == {"步骤": [{"设备": "射灯", "动作": "off", "值": None}], "保持原状": ["灯带1"]}
    assert "灯带1保持不变" in render(result)


@pytest.mark.parametrize(
    "role,expected", [("保持不变", "保持不变"), ("延时开启", "20 秒后打开"), ("立即开启", "停止")]
)
def test_delay_uses_roles_and_never_becomes_immediate(monkeypatch, role, expected):
    def probe(kind, data):
        if kind == "nine":
            return receipt("future_rule")

        def completion(system, text, schema, limit):
            assert "秒" in text and "20" not in text and "射灯" not in text
            timing = _cancelled() if role == "保持不变" else _delayed()
            return json.dumps(timing | {"灯A": role})

        monkeypatch.setattr(teacher, "_complete", completion)
        return teacher.suggest(data)

    r = preview(("别在" if role == "保持不变" else "") + "20秒后开射灯", probe=probe)
    message = render(r)
    assert expected in message and "未操作设备，未创建预约" in message
    assert r["实物写入"] is r["云端调用"] is False


@pytest.mark.parametrize("bad", ["0%", "150%", "-3%", "70.5%", "8:30", "5小时", "1万秒"])
def test_broken_or_unsupported_values_cannot_be_dropped(bad):
    r = preview(
        "打开灯带1" + bad, probe=lambda *_: receipt("turn_on", target="色温灯1"), use_local_teacher=False
    )
    assert r["计划"] is None


def test_more_than_one_scalar_requires_agreement_on_each_action(monkeypatch):
    payload = dict(
        targets=["灯D", "灯B"],
        values=["亮度值J", "亮度值T"],
        instruction="灯D调到亮度值J，灯B调到亮度值T",
        request_id="abc",
        local_review=True,
    )
    monkeypatch.setattr(teacher, "_complete", lambda *_: json.dumps({"灯A": "设亮度", "灯B": "设亮度"}))
    monkeypatch.setattr(
        teacher,
        "_full_plan",
        lambda _p: json.dumps({"steps": [{"target": "灯A", "action": "bright"}], "preserve": ["灯B"]}),
    )
    with pytest.raises(ValueError, match="conflicting_roles"):
        teacher.suggest(payload)


def test_swapped_one_use_tags_round_trip_without_cascading_replacements(monkeypatch):
    payload = dict(
        targets=["灯B", "灯A"],
        values=["亮度值Y", "亮度值X"],
        instruction="灯B调到亮度值Y，灯A调到亮度值X",
        request_id="abc",
    )

    def respond(p):
        assert p["instruction"] == "灯A调到亮度值X，灯B调到亮度值Y"
        return json.dumps(
            dict(
                request_id=p["request_id"],
                steps=[
                    dict(target=t, action="bright", value=v)
                    for t, v in zip(p["targets"], p["values"], strict=True)
                ],
                preserve=[],
            )
        )

    monkeypatch.setattr(teacher, "_decide_roles", respond)
    plan = json.loads(teacher.review_targets(payload))
    assert [(s["target"], s["value"]) for s in plan["steps"]] == [("灯B", "亮度值Y"), ("灯A", "亮度值X")]


def test_outbound_vocabulary_does_not_inherit_local_free_input():
    ctx = Context("actor", "thread", "room", {"射灯": "q"}, True, False)
    with pytest.raises(Rejected, match="unsupported_projection"):
        project("假如要打开射灯该怎么说", ctx)


def test_web_renderer_rejects_out_of_scope_receipts():
    for key in ("实物写入", "云端调用"):
        data = {"实物写入": False, "云端调用": False}
        data[key] = True
        with pytest.raises(ValueError, match="invalid_lab_receipt"):
            render(data)


def test_reproducible_archive_contains_no_external_or_device_entrypoints():
    builder = Path(__file__).resolve().parents[1] / "scripts/build_mentor_preview.py"
    spec = importlib.util.spec_from_file_location("mentor_build", builder)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    a, b = io.BytesIO(), io.BytesIO()
    mod.build(a)
    mod.build(b)
    assert a.getvalue() == b.getvalue()
    with ZipFile(a) as bundle:
        assert set(bundle.namelist()) == {"main.py", "plugin.yaml"} | {
            f"mentor/{name}.py"
            for name in (
                "__init__",
                "local_teacher",
                "nine_wire",
                "privacy",
                "session",
                "routing",
                "preview",
                "power_review",
                "power_selection",
                "web",
            )
        }
        for name in bundle.namelist():
            if name.endswith(".py"):
                compile(bundle.read(name), name, "exec")


@pytest.mark.parametrize(
    "duration,seconds",
    [
        ("一秒", 1),
        ("两分钟", 120),
        ("十秒", 10),
        ("十一秒", 11),
        ("二十秒", 20),
        ("九十九分钟", 5940),
        ("半分钟", 30),
    ],
)
def test_spoken_duration_stays_local_and_stays_bound(monkeypatch, duration, seconds):
    raw = f"等{duration}再开灯带1，灯带2不用调"

    def probe(kind, data):
        if kind == "nine":
            assert data == raw
            return receipt("future_rule")
        assert kind == "teacher" and data["local_review"] is True
        assert len(data["values"]) == 1 and data["values"][0].startswith("时长")
        assert duration not in data["instruction"] and "灯带" not in data["instruction"]
        return teacher.suggest(data)

    def complete(system, text, schema, limit):
        assert "时长X秒" in text and duration not in text
        return json.dumps(_delayed() | {"灯A": "延时开启", "灯B": "保持不变"})

    monkeypatch.setattr(teacher, "_complete", complete)
    out = guarded_preview(raw, probe=probe)
    assert out["计划"] == {
        "步骤": [{"设备": "灯带1", "动作": "delay_on", "值": seconds}],
        "保持原状": ["灯带2"],
    }
    message = render(out)
    assert f"{seconds} 秒后打开灯带1" in message and "未操作设备，未创建预约" in message
    public = Context("actor", "thread", "room", {"灯带1": "a", "灯带2": "b"}, True, False)
    with pytest.raises(Rejected, match="unsupported_projection"):
        project(raw, public)


@pytest.mark.parametrize("text", ["二十秒后打开筒灯", "打开筒灯，等半分钟再做", "两分钟后打开筒灯"])
def test_spoken_time_prevents_a_premature_power_proposal(text):
    from ldm.mentor.preview import _bound_values
    from ldm.mentor.privacy import Plan, Step

    def immediate(kind, data):
        assert kind == "nine" and data == text
        return receipt("turn_on", target="色温灯2")

    assert preview(text, probe=immediate, use_local_teacher=False)["计划"] is None
    assert not _bound_values(text, Plan((Step("色温灯2", "delay_on", 999),)))


@pytest.mark.parametrize(
    "amount",
    [
        "一二秒",
        "一分二十秒",
        "二点五秒",
        "零秒",
        "负二十秒",
        "两三分钟",
        "几秒",
        "一百秒",
        "一分半分钟",
        "十秒半",
        "二十秒左右",
        "两分钟又二十秒",
        "20秒和十秒",
        "半秒",
    ],
)
def test_spoken_time_does_not_bind_a_partial_or_ambiguous_amount(amount):
    text = f"等{amount}再打开射灯"
    ctx = Context("actor", "thread", "room", {"射灯": "d"}, True, False)
    from ldm.mentor.preview import _LocalReview

    with pytest.raises(Rejected, match="invalid_amount"):
        _LocalReview(text, ctx)
    assert (
        preview(text, probe=lambda *_: receipt("turn_on", target="色温灯4"), use_local_teacher=False)["计划"]
        is None
    )


@pytest.mark.parametrize(
    "text,lamp,seconds",
    [
        ("灯带1二十秒后再开", "灯带1", 20),
        ("灯带2 半分钟后再开", "灯带2", 30),
        ("灯带2 15秒后再开", "灯带2", 15),
        ("灯带1两分钟后再开", "灯带1", 120),
    ],
)
def test_duration_after_a_numbered_lamp_keeps_separate_bindings(text, lamp, seconds):
    from ldm.mentor.preview import LAMPS, _bound_values, _LocalReview
    from ldm.mentor.privacy import Plan, Step

    ctx = Context("actor", "thread", "room", LAMPS, True, False)
    projection = _LocalReview._prepare(text, ctx)
    assert list(projection.bindings.values()) == [("lamp", LAMPS[lamp]), ("seconds", seconds)]
    assert _bound_values(text, Plan((Step(LAMPS[lamp], "delay_on", seconds),)))
    assert not _bound_values(text, Plan((Step(LAMPS[lamp], "on"),)))
    if "15" not in text:
        with pytest.raises(Rejected):
            project(text, ctx)


@pytest.mark.parametrize(
    "text",
    ["灯带120秒后开", "把灯带260%亮度打开", "灯带12十秒后再开", "灯带1等3二十秒再开", "灯带2３秒后再开"],
)
def test_numbered_lamp_cannot_absorb_part_of_an_ambiguous_number(text):
    from ldm.mentor.preview import LAMPS, _bound_values, _LocalReview
    from ldm.mentor.privacy import Plan, Step

    ctx = Context("actor", "thread", "room", LAMPS, True, False)
    with pytest.raises(Rejected, match="invalid_amount"):
        _LocalReview(text, ctx)
    assert not _bound_values(text, Plan((Step(LAMPS["灯带1"], "delay_on", 20),)))


def test_duration_normalization_cannot_introduce_a_numbered_lamp():
    from ldm.mentor.preview import LAMPS, _LocalReview

    ctx = Context("actor", "thread", "room", LAMPS, True, False)
    with pytest.raises(Rejected, match="no_explicit_target"):
        _LocalReview("灯带一秒后再开", ctx)
    other = Context("actor", "thread", "room", {"灯带3": "c"}, True, False)
    with pytest.raises(Rejected, match="invalid_amount"):
        _LocalReview("灯带1二十秒后打开灯带3", other)
    projected = _LocalReview._prepare("灯带3半分钟后再开", other)
    assert list(projected.bindings.values()) == [("lamp", "c"), ("seconds", 30)]


def test_spoken_time_is_not_an_instruction_to_act(monkeypatch):
    def probe(kind, data):
        if kind == "nine":
            return receipt("future_rule")
        return teacher.suggest(data)

    for answer in ("保持不变", "立即开启"):
        monkeypatch.setattr(teacher, "_complete", lambda *_: json.dumps(_cancelled() | {"灯A": answer}))
        result = preview("别在二十秒后开射灯", probe=probe)
        assert result["计划"] is None or not result["计划"]["步骤"]


@pytest.mark.parametrize(
    "reason,phrase",
    [("invalid_amount", "时长或亮度值"), ("unconfirmed_roles", "没有生成计划")],
)
def test_preview_explains_why_a_missing_plan_is_different_from_a_preview(reason, phrase):
    failed = {
        "结果": reason,
        "实物写入": False,
        "云端调用": False,
        "路径": "停止",
        "计划": None,
        "总耗时毫秒": 1,
    }
    message = render(failed)
    assert phrase in message and "请说明每盏灯的操作" not in message
    assert message.startswith("**合成房间 · 仅预览**") and message.endswith("未操作设备，未创建预约。")


@pytest.mark.parametrize(
    "timing,role,expected",
    [
        ("维持一段时间", "延时开启", "暂不支持"),
        ("维持一段时间", "保持不变", "暂不支持"),
        ("不操作", "延时开启", "停止"),
        ("不确定", "延时开启", "停止"),
        ("等待后执行", "立即开启", "停止"),
        (None, "延时开启", "停止"),
        ("未知", "延时开启", "停止"),
    ],
)
def test_duration_may_veto_but_never_authorize_a_delay(monkeypatch, timing, role, expected):
    calls = []

    def complete(prompt, text, schema, limit):
        assert "时长用途" in prompt and "时长用途" in schema["required"]
        assert "灯带1" not in text and "二十" not in text and "20" not in text
        calls.append(1)
        reply = {"最终要求": "仍需执行", "执行时点": "仅一次未来动作", "灯A": role}
        if timing is not None:
            reply["时长用途"] = timing
        return json.dumps(reply)

    monkeypatch.setattr(teacher, "_complete", complete)

    def probe(kind, data):
        if kind == "nine":
            return receipt("turn_on", target="色温灯1")
        assert kind == "teacher"
        return teacher.suggest(data)

    result = guarded_preview("把灯带1开二十秒", probe=probe)
    assert calls == [1] and result["计划"] is None
    assert expected in render(result)


def test_no_time_question_for_an_untimed_request(monkeypatch):
    def normal(prompt, text, schema, limit):
        assert "时长用途" not in prompt and schema["required"] == ["灯A"]
        return json.dumps({"灯A": "立即开启"})

    monkeypatch.setattr(teacher, "_complete", normal)
    result = teacher.review_targets(
        dict(targets=["灯Q"], values=[], instruction="打开灯Q", request_id="trial")
    )
    assert json.loads(result)["steps"] == [dict(target="灯Q", action="on", value=None)]


def _delayed():
    return {"最终要求": "仍需执行", "执行时点": "仅一次未来动作", "时长用途": "等待后执行"}


def _cancelled():
    return {"最终要求": "已经撤回", "执行时点": "无", "时长用途": "不操作"}


@pytest.mark.parametrize(
    "change",
    [
        {"最终要求": "已经撤回"},
        {"最终要求": "不明确"},
        {"最终要求": "只讨论"},
        {"执行时点": "多个时点"},
        {"执行时点": "无"},
        {"执行时点": "其他"},
        {"灯B": "立即开启"},
        {"灯B": "设亮度"},
    ],
)
def test_timed_role_disagreement_never_becomes_partial_plan(monkeypatch, change):
    def complete(prompt, text, schema, limit):
        return json.dumps(_delayed() | {"灯A": "延时开启", "灯B": "保持不变"} | change)

    monkeypatch.setattr(teacher, "_complete", complete)
    with pytest.raises(ValueError, match="duration_unsupported|unverified_timing"):
        teacher.review_targets(
            dict(
                targets=["灯A", "灯B"],
                values=["时长K"],
                instruction="时长K后打开灯A，灯B不动",
                request_id="trial",
            )
        )
