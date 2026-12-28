"""Check the isolated pair-level route without device I/O or a model server."""

import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

from ldm.mentor import nine_wire, web
from ldm.mentor import preview_levels as levels

TEXT = "帮我把筒灯开到35%亮度，并关掉灯带2"
ROOT = Path(__file__).resolve().parents[1]


def exercise(
    text=TEXT,
    *,
    intent="operate",
    scene="delegate",
    speech="实际",
    when="不限",
    effect="百分比",
    order="没有时序词",
    where="默认",
    role="关闭",
    other="off",
    extra=False,
    swap=False,
    form="立即调整",
    broken=False,
    bad_receipt=False,
    companion="保持",
    method="普通调整",
    location="无位置",
):
    calls = []

    def score(schema, context, raw):
        assert raw == text
        calls.append(schema)
        receipt = dict(model=nine_wire.MODEL, mode="advice", inference_ms=5, executed=False)
        if schema == "scene.catalog":
            assert "devices" not in context and len(context["office_turn"]) == 32
            return dict(receipt, action=scene)
        assert schema == "request.purpose" and context == {}
        return dict(receipt, purpose=intent) | {"executed": bad_receipt}

    def roles(payload):
        assert payload["local_review"] is True
        assert all(n not in payload["instruction"] for n in nine_wire.LAMPS)
        assert "35" not in payload["instruction"]
        a, b = payload["targets"]
        if swap:
            b, a = a, b
        steps = [dict(target=a, action="bright", value=payload["values"][0])]
        if other:
            steps.append(dict(target=b, action=other, value=None))
        return json.dumps(dict(request_id=payload["request_id"], steps=steps, preserve=[] if other else [b]))

    def complete(system, source, schema, limit):
        calls.append("mentor")
        assert text in source
        if broken:
            return '{"类别":"不限","类别":"不限"}'
        key = schema["required"][0]
        if key == "涉及设备":
            assert system.endswith(levels.LEVEL)
            return json.dumps(
                {
                    "涉及设备": ["筒灯", "灯带2"] + (["音响"] if extra else []),
                    "形式": form,
                    "筒灯": "设亮度",
                    "灯带2": role,
                    "灯带1": "未提及",
                    "射灯": "未提及",
                }
            )
        if key == "类别":
            if system.startswith(levels.PRESERVE):
                assert "只问「灯带2」" in system
                return json.dumps({key: companion})
            return json.dumps(
                {
                    key: {
                        levels.WHEN: when,
                        levels.SPEECH: speech,
                        levels.preview_checks.PROMPTS["PROMPT"]: effect,
                        levels.METHOD: method,
                        levels.RELATIVE_LOCATION: location,
                    }[system]
                }
            )
        return json.dumps({key: {"地点": where, "时序判断": order}[key]})

    out = levels.evaluate(text, score=score, complete=complete, roles=roles)
    assert out["实物写入"] is out["云端调用"] is False
    return out, calls


def test_pair_is_checked_before_it_is_displayed():
    result, calls = exercise()
    assert calls[:2] == ["scene.catalog", "request.purpose"]
    assert "把筒灯亮度调到 35%，关闭灯带2。" in web.render(result)
    assert "未操作设备，未创建预约" in web.render(result)
    out, _ = exercise("筒灯亮度设为35%，灯带2不要动", other=None, role="保持")
    assert "灯带2保持不变" in web.render(out)


@pytest.mark.parametrize(
    "mistake",
    [
        dict(when="有要求"),
        dict(where="待核实"),
        dict(speech="讨论"),
        dict(order="明确时序词"),
        dict(role="打开"),
        dict(other="on"),
        dict(swap=True),
        dict(extra=True),
        dict(broken=True),
        dict(form="不能并行执行"),
        dict(effect="其他"),
        dict(other=None, role="保持", companion="另有要求"),
        dict(method="特殊效果"),
        dict(location="位置"),
    ],
)
def test_disagreements_and_broken_replies_do_not_generate_any_steps(mistake):
    result, _ = exercise(**mistake)
    assert result["计划"] is None and "35%" not in web.render(result)


@pytest.mark.parametrize(
    "early",
    [
        dict(intent="rule"),
        dict(intent="help"),
        dict(intent="read"),
        dict(intent="hold"),
        dict(intent="text"),
        dict(scene="run_scene"),
        dict(bad_receipt=True),
    ],
)
def test_disallowed_purpose_or_scene_does_not_reach_mentor(early):
    result, calls = exercise(**early)
    assert result["计划"] is None and "mentor" not in calls


def test_private_context_stays_out_of_mentor():
    result, calls = exercise("把卧室的筒灯调到35%，关闭灯带2")
    assert result["结果"] == "local_only" and calls == ["scene.catalog", "request.purpose"]


@pytest.mark.parametrize(
    "text",
    [
        "筒灯调到40%",
        "打开筒灯和灯带1",
        "1分钟后把筒灯调到40%，顺便关闭灯带1",
        "筒灯调到40%，灯带1调到20%",
        "筒灯调到40%，灯带1和灯带2关掉",
    ],
)
def test_different_requests_are_outside_this_study(text):
    assert not levels.fits(text)
    with pytest.raises(ValueError, match="outside_level_study"):
        levels.evaluate(text)


def test_isolated_artifact_leaves_the_office_implementation_intact(tmp_path):
    paths = [tmp_path / "prior.pyz", tmp_path / "levels.pyz"]
    for path, flag in zip(paths, ("--office-preview", "--preview-level-study"), strict=True):
        subprocess.run(
            [sys.executable, "-B", str(ROOT / "scripts/build_mentor_native.py"), flag, str(path)],
            capture_output=True,
            check=True,
        )
    with ZipFile(paths[0]) as old, ZipFile(paths[1]) as new:
        assert set(new.namelist()) == set(old.namelist()) | {"mentor/preview_levels.py"}
        assert b"preview_levels" not in old.read("mentor/office_preview.py")
        assert b"preview_levels.fits" in new.read("mentor/office_preview.py")
        for path in old.namelist():
            if path != "mentor/office_preview.py":
                assert old.read(path) == new.read(path)
    run = subprocess.run(
        [sys.executable, "-I", "-B", str(paths[1])],
        input=b'{"synthetic_preview":true}\n',
        capture_output=True,
        check=True,
    )
    assert json.loads(run.stdout) == {"error": "unavailable"}
