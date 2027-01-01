"""Exercise the isolated lamp coverage study without a model or any gateway."""

import json
import runpy
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

from ldm.mentor import level_coverage as level
from ldm.mentor import pair_coverage as coverage

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("unit", ["%", "％"])
@pytest.mark.parametrize("verdict, expected", [("恰好覆盖", coverage.LEVEL), ("不能覆盖", coverage.OTHER)])
def test_question_receives_just_the_original_text(unit, verdict, expected):
    text = f"把壁灯调到48{unit}，把台灯关上"
    calls = []

    def complete(prompt, source, schema, limit):
        assert prompt == level.PROMPT
        assert json.loads(source) == {"原话": text}
        assert schema["additionalProperties"] is False and schema["required"] == ["类别"]
        assert schema["properties"]["类别"]["enum"] == ["恰好覆盖", "不能覆盖"]
        calls.append(limit)
        return json.dumps({"类别": verdict})

    assert level.classify(text, complete) == expected
    assert calls == [32]


@pytest.mark.parametrize(
    "answer",
    [
        '{"类别":"开关"}',
        '{"类别":"恰好覆盖","ok":true}',
        '{"类别":"不能覆盖","类别":"恰好覆盖"}',
        "[]",
        "null",
        "bad",
    ],
)
def test_invalid_or_ambiguous_response_is_never_a_positive(answer):
    with pytest.raises(ValueError):
        level.classify("阅读灯20%，台灯别动", lambda *_: answer)


@pytest.mark.parametrize("text", ["请把两盏灯都打开", "关台灯，不改壁灯", "过20秒开台灯", "解释这句话"])
def test_without_unit_preserves_the_exact_existing_call(text):
    calls = []

    def complete(*args):
        calls.append(args)
        return '{"类别":"其他"}'

    assert level.classify(text, complete) == coverage.classify(text, complete)
    assert len(calls) == 2 and calls[0] == calls[1]


def test_candidate_does_not_change_default_or_other_checks(tmp_path):
    build = runpy.run_path(str(ROOT / "scripts/build_mentor_native.py"))["build"]
    base, alt, repeat = [tmp_path / f"{k}.pyz" for k in ("base", "study", "again")]
    pin = build(base)
    assert build(alt, level_coverage_study=True) != pin
    assert build(repeat) == pin
    with pytest.raises(ValueError, match="multiple_studies"):
        build(tmp_path / "invalid.pyz", level_coverage_study=True, effect_keep_review=True)
    with ZipFile(base) as old, ZipFile(alt) as new:
        assert set(new.namelist()) == set(old.namelist()) | {"mentor/level_coverage.py"}
        assert [k for k in old.namelist() if old.read(k) != new.read(k)] == ["mentor/pair_review.py"]
        assert new.read("mentor/pair_review.py").replace(b"from . import level_coverage\n", b"").replace(
            b"level_coverage.classify", b"pair_coverage.classify"
        ) == old.read("mentor/pair_review.py")
    # Exercise the code in the actual package. Deliberately contradict the
    # other-lamp decision and the raw role so coverage alone cannot pass.
    code = """
import json, sys
sys.path.insert(0, sys.argv[1])
from mentor import pair_review as pair, level_coverage as level, pair_coverage as checks
from mentor.power_review import SCOPE_REVIEW
from mentor.nine_wire import MODEL
text = "灯带1调到35%，射灯关掉"
def score(*args):
    return dict(model=MODEL, mode="advice", executed=False, inference_ms=1, purpose="operate")
def alias(data):
    a,b = data["targets"]
    return json.dumps(dict(request_id=data["request_id"], steps=[
        dict(target=a,action="bright",value=data["values"][0]),
        dict(target=b,action="off",value=None)], preserve=[]))
def complete(prompt, source, schema, limit):
    assert json.loads(source)["原话"] == text
    if prompt == level.PROMPT:
        return json.dumps({"类别": verdict})
    if prompt == checks.OTHER_LAMP:
        return json.dumps({"类别": companion})
    if prompt == checks.SPEECH:
        return json.dumps({"类别":"请求"})
    if prompt == pair.ORDER_PROMPT:
        return json.dumps({"时序判断":"没有时序词"})
    if prompt == SCOPE_REVIEW:
        return json.dumps({"地点":"默认"})
    assert prompt.startswith(pair.PROMPT)
    return json.dumps({"涉及设备":["灯带1","射灯"],"形式":"立即调整",
        "灯带1":"设亮度","灯带2":"未提及","射灯":switch,"筒灯":"未提及"})
for verdict,companion,switch,expected in [
    ("恰好覆盖","开关","关闭",True), ("不能覆盖","开关","关闭",False),
    ("恰好覆盖","保留","关闭",False), ("恰好覆盖","开关","打开",False)]:
    r=pair.evaluate_complete(text,score=score,complete=complete,roles=alias)
    assert ("goals" in r) is expected, r
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", code, str(alt)], cwd=tmp_path, check=True, timeout=20)
