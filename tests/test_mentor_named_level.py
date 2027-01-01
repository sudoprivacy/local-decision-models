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
    overlap = tmp_path / "overlap.pyz"
    checksum = build(overlap, overlap_names_study=True)
    assert build(tmp_path / "overlap-again.pyz", overlap_names_study=True) == checksum
    with pytest.raises(ValueError, match="multiple_studies"):
        build(tmp_path / "invalid-overlap.pyz", level_first_study=True, overlap_names_study=True)
    with ZipFile(study) as before, ZipFile(overlap) as after:
        assert set(after.namelist()) == set(before.namelist()) | {"mentor/parallel_level.py"}
        assert [k for k in before.namelist() if before.read(k) != after.read(k)] == ["mentor/pair_review.py"]
    split = tmp_path / "split.pyz"
    checksum = build(split, split_names_study=True)
    assert build(tmp_path / "split-again.pyz", split_names_study=True) == checksum
    with pytest.raises(ValueError, match="multiple_studies"):
        build(tmp_path / "invalid-split.pyz", split_names_study=True, overlap_names_study=True)
    with ZipFile(overlap) as before, ZipFile(split) as after:
        assert set(after.namelist()) == set(before.namelist()) | {"mentor/split_level.py"}
        assert [k for k in before.namelist() if before.read(k) != after.read(k)] == ["mentor/pair_review.py"]
    # Run packaged workers with identical replies, including a conflicting switch direction.
    code = r"""
import json, sys, time, threading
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
        calls.append("name")
        seen.set()
        return json.dumps({"射灯":"调光","筒灯":direction})
    if prompt==pair_coverage.SPEECH:
        return json.dumps({"类别":"请求"})
    if prompt==pair.ORDER_PROMPT:
        return json.dumps({"时序判断":"没有时序词"})
    if prompt==SCOPE_REVIEW:
        return json.dumps({"地点":"默认"})
    if sys.argv[2]=="split":
        from mentor import split_level
        if prompt==split_level.ROLES:
            calls.append("roles")
            rated.set()
            return json.dumps({"灯带1":"未提及","灯带2":"未提及","筒灯":"关闭","射灯":"设亮度"})
        assert prompt==split_level.SCOPE
        assert seen.wait(3) and rated.wait(3)
        calls.append("scope")
        return json.dumps({"涉及设备":["射灯","筒灯"],"形式":"立即调整"})
    assert prompt.startswith(pair.PROMPT)
    if sys.argv[2]=="overlap":
        assert seen.wait(3)
    return json.dumps({"涉及设备":["射灯","筒灯"],"形式":"立即调整",
        "灯带1":"未提及","灯带2":"未提及","筒灯":"关闭","射灯":"设亮度"})
for coverage,direction,expected in [
    ("恰好覆盖","关闭",True), ("不能覆盖","关闭",False),
    ("恰好覆盖","保持",False), ("恰好覆盖","打开",False),("恰好覆盖","不明",False)]:
    calls=[]
    seen=threading.Event()
    rated=threading.Event()
    result=pair.evaluate_complete(text,score=score,complete=complete,roles=alias)
    assert ("goals" in result) is expected,result
    assert calls.count("coverage")==1 and {"purpose","other","alias"}<=set(calls)
    if sys.argv[2]=="first":
        assert calls[0]=="coverage",calls
    assert calls.count("name")==int(sys.argv[2] in ("overlap","split") or coverage=="恰好覆盖")
    assert calls.count("roles")==calls.count("scope")==int(sys.argv[2]=="split")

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
    for archive, mode in [(study, "named"), (first, "first"), (overlap, "overlap"), (split, "split")]:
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


def test_overlap_requires_exact_schedule_anchors():
    transform = runpy.run_path(str(ROOT / "scripts/build_mentor_native.py"))["_overlap_names"]
    source = (ROOT / "src/ldm/mentor/pair_review.py").read_text("utf8")
    with pytest.raises(ValueError, match="missing_name_schedule_entry"):
        transform(source)
    ready = source.replace(
        "pair_coverage.level_companion(text, (op for op, _ in actions.values()), complete)",
        "named_level.agrees(text, goals, complete)",
    )
    with pytest.raises(ValueError, match="missing_name_schedule_entry"):
        transform(ready + ready)
    compile(transform(ready), "candidate.py", "exec")


@pytest.mark.parametrize("unit", ["%", "％"])
def test_overlap_binds_original_question_and_never_resubmits(unit):
    from concurrent.futures import ThreadPoolExecutor

    from ldm.mentor.parallel_level import schedule

    text = f"射灯调到70{unit}，关闭筒灯"
    calls = []

    def model(*args):
        calls.append(args)
        return json.dumps({"筒灯": "关闭", "射灯": "调光"})

    with ThreadPoolExecutor(max_workers=1) as pool:
        receive = schedule(pool, text, model)
    assert check.agrees(text, GOALS, receive)
    assert len(calls) == 1
    prompt, source, schema, limit = calls[0]
    other_order = dict(reversed(schema.items()))
    for changed in [
        (prompt + " ", source, schema, limit),
        (prompt, source + " ", schema, limit),
        (prompt, source, other_order, limit),
        (prompt, source, schema, limit + 1),
    ]:
        with pytest.raises(ValueError, match="unexpected_named_question"):
            receive(*changed)
    with pytest.raises(ValueError, match="unexpected_named_question"):
        check.agrees(text + "。", GOALS, receive)
    assert len(calls) == 1


def test_overlap_does_not_retry_a_failed_vote():
    from concurrent.futures import ThreadPoolExecutor

    from ldm.mentor.parallel_level import schedule

    text = "射灯调到70%，关闭筒灯"
    calls = []

    def unavailable(*args):
        calls.append(args)
        raise TimeoutError("no_reply")

    with ThreadPoolExecutor(max_workers=1) as pool:
        assert schedule(pool, "打开射灯，关闭筒灯", unavailable) is unavailable
        with pytest.raises(ValueError, match="expected_named_pair"):
            schedule(pool, "射灯调到70%", unavailable)
        receive = schedule(pool, text, unavailable)
    with pytest.raises(TimeoutError, match="no_reply"):
        check.agrees(text, GOALS, receive)
    assert len(calls) == 1
