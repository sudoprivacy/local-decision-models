"""Isolated comparison only. The candidate sees neither device state nor a plan."""

import io
import json
import runpy
import subprocess
import sys
from functools import partial
from zipfile import ZipFile

import pytest
from test_mentor_keep_correction import SCRIPTS, TEXT, fake, packet

from ldm.mentor import (
    keep_correction,
    keep_ordinary,
    keep_overlap,
    keep_review,
    native_power,
    pair_coverage,
    pair_instruction,
    pair_review,
    power_review,
)


def submit(complete, query, *, text=TEXT):
    start = {"schema": keep_overlap.SCHEMA, "text": text, "id": "2" * 32}
    finish = {"schema": keep_overlap.SCHEMA, "query": query, "id": start["id"]}
    source = io.BytesIO(b"".join(json.dumps(msg).encode() + b"\n" for msg in (start, finish)))
    sink = io.BytesIO()
    keep_overlap.serve(source, sink, begin=partial(keep_ordinary.begin, complete=complete))
    response = json.loads(sink.getvalue())
    if "review" in response:
        assert response["binding"] == native_power._binding([start, finish, response["review"]])
    return response


@pytest.mark.parametrize("category", ["普通或不明", "明确更正", "过程", "超出范围", "不执行"])
def test_only_ordinary_role_timing_and_speech_questions_change(monkeypatch, category):
    complete, log = fake(monkeypatch, changes={"edit": {"性质": category}})
    expected = {pair_instruction.ROLES, pair_instruction.WHEN, pair_coverage.SPEECH}
    assert set(keep_ordinary._DETAILS) == expected
    before = pair_instruction.evaluate_complete

    def check(text, *, complete):
        for prompt in (*expected, pair_review.ORDER_PROMPT):
            changed = category == "普通或不明" and prompt in expected
            reply = complete(prompt, "source", {"tag": "sentinel"}, 47)
            assert reply == prompt + (keep_ordinary._DETAILS[prompt] if changed else "")
        if category == "明确更正":
            return before(text, complete=complete)
        return {"source": "independent_pair", "reason": "scope"}

    def inspect(prompt, source, schema, limit):
        if source == "source":
            assert schema == {"tag": "sentinel"} and limit == 47
            return prompt
        if category != "明确更正" and prompt.startswith(power_review.POWER_REVIEW):
            assert keep_correction._POWER not in prompt
            return '{"涉及设备":[],"请求类型":"其他请求","决定":"不执行"}'
        return complete(prompt, source, schema, limit)

    monkeypatch.setattr(pair_instruction, "evaluate_complete", check)
    query = packet()
    result = submit(inspect, query)["review"]
    assert result["executed"] is result["pair"]["executed"] is False
    if category == "明确更正":
        assert keep_review.checked(query, result) == ("灯带1", False, "筒灯")
        assert sorted(log) == sorted(["edit", "scope", "pair", "place", "inventory", "timing", "blind"])
    else:
        assert keep_review.checked(query, result) is None
        assert sorted(log) == ["edit", "place"]


@pytest.mark.parametrize(
    "changes",
    [
        {"edit": {"依据": "没有这句话"}},
        {"edit": {"废止": "关"}},
        {"inventory": {"附加要求": "有"}},
        {"inventory": {"全部设备": ["筒灯", "灯带1", "窗帘"]}},
        {"timing": {"约定时机": "是"}},
        {"timing": {"多次变化": "是"}},
        {"timing": {"附加事项": "是"}},
        {"scope": {"类别": "其他"}},
        {"place": {"地点": "待核实"}},
        {"blind": {"决定": "立即开启灯带1"}},
        {"blind": {"决定": "立即关闭筒灯"}},
        {"roles": {"筒灯": {"op": "on", "value": None}}},
    ],
)
def test_wording_cannot_override_a_veto(monkeypatch, changes):
    complete, log = fake(monkeypatch, changes=changes)
    query = packet()
    result = submit(complete, query)["review"]
    assert keep_review.checked(query, result) is None
    assert log.count("blind") <= 1 and log.count("pair") == log.count("edit") == 1


def test_binding_discard_and_unavailability(monkeypatch):
    complete, _ = fake(monkeypatch)
    assert submit(complete, None)["review"] is None
    error = {"error": "unavailable"}
    assert submit(complete, packet(), text=TEXT + "。") == error
    assert submit(complete, dict(packet(), observed_at="2001-01-01T00:00:00Z")) == error
    assert submit(lambda *_: "{}", packet()) == error


def test_isolated_binary_preserves_the_original_modules(tmp_path):
    build = runpy.run_path(str(SCRIPTS / "build_mentor_native.py"))["build"]
    old, new = tmp_path / "old.pyz", tmp_path / "new.pyz"
    build(old, overlap_correction_keep_review=True)
    pin = build(new, ordinary_keep_review=True)
    assert pin == build(tmp_path / "repeat.pyz", ordinary_keep_review=True)
    with pytest.raises(ValueError, match="multiple_studies"):
        build(tmp_path / "mixed.pyz", ordinary_keep_review=True, overlap_correction_keep_review=True)
    with ZipFile(old) as before, ZipFile(new) as after:
        assert set(after.namelist()) == {*before.namelist(), "mentor/keep_ordinary.py"}
        assert all(before.read(k) == after.read(k) for k in before.namelist() if k != "__main__.py")
        assert b"mentor.keep_ordinary" in after.read("__main__.py")
    response = subprocess.run(
        [sys.executable, "-I", "-B", str(new)], input=b"{}\n", capture_output=True, check=True, timeout=12
    )
    assert json.loads(response.stdout) == {"error": "unavailable"}
