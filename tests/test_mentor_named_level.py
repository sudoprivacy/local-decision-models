"""The independent lamp check must bind the requested direction to the correct name."""

import json
import runpy
import subprocess
import sys
from itertools import permutations
from pathlib import Path
from zipfile import ZipFile

import pytest

from ldm.mentor import named_level as check
from ldm.mentor.nine_wire import LAMPS

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("level,other", tuple(permutations(LAMPS, 2)))
@pytest.mark.parametrize("op,clause", [("on", "点亮"), ("off", "关上"), ("preserve", "不要改动")])
@pytest.mark.parametrize("reverse", [True, False])
def test_named_direction_and_temporal_order(level, other, op, clause, reverse):
    parts = [f"{level}调到51％", f"{clause}{other}"]
    text = "，".join(reversed(parts) if reverse else parts)
    goals = {other: dict(op=op, value=None), level: dict(op="bright", value=51)}
    answers = {level: "调光", other: {"on": "打开", "off": "关闭", "preserve": "保持"}[op]}
    calls = []

    def complete(prompt, source, schema, limit):
        fields = [level, other] if reverse else [other, level]
        assert json.loads(source) == {"原话": text, "灯具": fields}
        assert prompt == check.PROMPT and limit == 56
        assert schema["required"] == fields and schema["additionalProperties"] is False
        assert list(schema["properties"]) == fields
        assert all(
            item["enum"] == ["调光", "打开", "关闭", "保持", "不明"] for item in schema["properties"].values()
        )
        calls.append(source)
        return json.dumps(answers)

    assert check.agrees(text, goals, complete)
    assert check.agrees(text, dict(reversed(goals.items())), complete)
    answers[level], answers[other] = answers[other], answers[level]
    assert not check.agrees(text, goals, complete)
    answers[level] = "调光"
    for answer in ("打开", "关闭", "保持", "不明", "调光"):
        answers[other] = answer
        assert check.agrees(text, goals, complete) is (answer == check.LABELS[op])
    assert len(set(calls)) == 1


GOALS = {"筒灯": {"op": "off", "value": None}, "射灯": {"op": "bright", "value": 70}}


@pytest.mark.parametrize(
    "reply",
    [
        "null",
        "[]",
        "{",
        '{"筒灯":"关闭","射灯":"调光","筒灯":"关闭"}',
        '{"筒灯":"关闭","射灯":"调光","灯带1":"保持"}',
        '{"筒灯":"关闭"}',
        '{"射灯":"调光","灯带2":"关闭"}',
        '{"筒灯":"开关","射灯":"调光"}',
        '{"筒灯":null,"射灯":"调光"}',
    ],
)
def test_reject_incomplete_or_unexpected_answers(reply):
    with pytest.raises(ValueError):
        check.agrees("关掉筒灯，射灯70%", GOALS, lambda *_: reply)


@pytest.mark.parametrize(
    "text, goals",
    [
        ("射灯70%", GOALS),
        ("筒灯和射灯都开", GOALS),
        ("关掉灯带1，射灯70%", GOALS),
        ("关掉筒灯，射灯70%，灯带2别动", GOALS),
        ("关掉筒灯，射灯70%", GOALS | {"筒灯": {"op": "bright"}}),
        ("关掉筒灯，射灯70%", GOALS | {"筒灯": {"op": "unknown"}}),
    ],
)
def test_wrong_scope_cannot_be_resolved_by_a_guess(text, goals):
    assert not check.agrees(text, goals, lambda *_: pytest.fail("wrong scope reached model"))


def test_isolated_build_changes_only_the_two_review_questions(tmp_path):
    build = runpy.run_path(str(ROOT / "scripts/build_mentor_native.py"))["build"]
    base, study, default = [tmp_path / name for name in ("level.pyz", "named.pyz", "default.pyz")]
    old = build(default)
    build(base, level_coverage_study=True)
    build(study, named_level_study=True)
    assert build(tmp_path / "repeat.pyz") == old
    with pytest.raises(ValueError, match="multiple_studies"):
        build(tmp_path / "invalid.pyz", named_level_study=True, level_coverage_study=True)
    with ZipFile(base) as before, ZipFile(study) as after:
        assert set(after.namelist()) == set(before.namelist()) | {"mentor/named_level.py"}
        assert [k for k in before.namelist() if before.read(k) != after.read(k)] == ["mentor/pair_review.py"]
        assert after.read("mentor/pair_review.py").replace(b"from . import named_level\n", b"").replace(
            b"named_level.agrees(text, goals, complete)",
            b"pair_coverage.level_companion(text, (op for op, _ in actions.values()), complete)",
        ) == before.read("mentor/pair_review.py")
    first = tmp_path / "first.pyz"
    digest = build(first, level_first_study=True)
    assert build(tmp_path / "first-again.pyz", level_first_study=True) == digest
    with pytest.raises(ValueError, match="multiple_studies"):
        build(tmp_path / "invalid-first.pyz", level_first_study=True, named_level_study=True)
    with ZipFile(study) as before, ZipFile(first) as after:
        assert before.namelist() == after.namelist()
        assert [k for k in before.namelist() if before.read(k) != after.read(k)] == ["mentor/pair_review.py"]
    # Run both packaged workers with identical replies, including a conflicting switch direction.
    code = r"""
import json, sys, time
sys.path.insert(0, sys.argv[1])
from mentor import pair_review as pair, level_coverage, named_level, pair_coverage
from mentor.power_review import SCOPE_REVIEW
from mentor.nine_wire import MODEL
text="射灯调到70%，关闭筒灯"
def score(*args):
    calls.append("purpose")
    return dict(model=MODEL,mode="advice",executed=False,inference_ms=1,purpose="operate")
def alias(data):
    calls.append("alias")
    a,b=data["targets"]
    return json.dumps(dict(request_id=data["request_id"],steps=[
        dict(target=a,action="bright",value=data["values"][0]),
        dict(target=b,action="off",value=None)],preserve=[]))
def complete(prompt,source,schema,limit):
    assert json.loads(source)["原话"]==text
    if prompt==level_coverage.PROMPT:
        time.sleep(.01)
        calls.append("coverage")
        return json.dumps({"类别":coverage})
    calls.append("other")
    if prompt==named_level.PROMPT:
        return json.dumps({"射灯":"调光","筒灯":direction})
    if prompt==pair_coverage.SPEECH:
        return json.dumps({"类别":"请求"})
    if prompt==pair.ORDER_PROMPT:
        return json.dumps({"时序判断":"没有时序词"})
    if prompt==SCOPE_REVIEW:
        return json.dumps({"地点":"默认"})
    assert prompt.startswith(pair.PROMPT)
    return json.dumps({"涉及设备":["射灯","筒灯"],"形式":"立即调整",
        "灯带1":"未提及","灯带2":"未提及","筒灯":"关闭","射灯":"设亮度"})
for coverage,direction,expected in [
    ("恰好覆盖","关闭",True), ("不能覆盖","关闭",False),
    ("恰好覆盖","保持",False), ("恰好覆盖","打开",False),("恰好覆盖","不明",False)]:
    calls=[]
    result=pair.evaluate_complete(text,score=score,complete=complete,roles=alias)
    assert ("goals" in result) is expected,result
    assert calls.count("coverage")==1 and {"purpose","other","alias"}<=set(calls)
    if sys.argv[2]=="first":
        assert calls[0]=="coverage",calls

# No percentages means the original coverage question is still used. The
# caller with coverage disabled must not inadvertently start it either.
text="射灯打开，关闭筒灯"
def power_roles(data):
    a,b=data["targets"]
    return json.dumps(dict(request_id=data["request_id"],steps=[
        dict(target=a,action="on",value=None),dict(target=b,action="off",value=None)],preserve=[]))
def power_vote(prompt,source,schema,limit):
    assert json.loads(source)["原话"]==text
    assert prompt not in (named_level.PROMPT,level_coverage.PROMPT)
    if prompt==pair_coverage.PROMPT:
        calls.append("power coverage")
        return json.dumps({"类别":pair_coverage.POWER})
    if prompt.startswith(pair.PROMPT):
        return json.dumps({"涉及设备":["射灯","筒灯"],"形式":"立即调整",
            "灯带1":"未提及","灯带2":"未提及","射灯":"打开","筒灯":"关闭"})
    return complete(prompt,source,schema,limit)
for evaluate,expected_calls in [(pair.evaluate_complete,1),(pair.evaluate,0)]:
    calls=[]
    result=evaluate(text,score=score,complete=power_vote,roles=power_roles)
    assert result["goals"]=={"射灯":{"op":"on","value":None},"筒灯":{"op":"off","value":None}}
    assert calls.count("power coverage")==expected_calls
"""
    for archive, mode in [(study, "named"), (first, "first")]:
        subprocess.run([sys.executable, "-I", "-B", "-c", code, str(archive), mode], cwd=tmp_path, check=True)


def test_level_first_requires_exact_schedule_anchors():
    transform = runpy.run_path(str(ROOT / "scripts/build_mentor_native.py"))["_level_first"]
    source = (ROOT / "src/ldm/mentor/pair_review.py").read_text("utf8")
    with pytest.raises(ValueError, match="missing_level_schedule_entry"):
        transform(source)
    ready = source.replace("pool.submit(pair_coverage.classify", "pool.submit(level_coverage.classify")
    with pytest.raises(ValueError, match="missing_level_schedule_entry"):
        transform(ready + ready)
    compile(transform(ready), "candidate.py", "exec")
