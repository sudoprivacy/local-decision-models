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
            return json.dumps({"灯A": role})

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
