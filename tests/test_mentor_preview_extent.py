"""A pair-only preview must not claim to cover additional room operations."""

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile

import pytest

from ldm.mentor import preview_extent, web

TEXT = "筒灯打开，射灯和其他灯一起关"
BASE = {
    "实物写入": False,
    "云端调用": False,
    "路径": "9B",
    "总耗时毫秒": 15,
    "结果": "ok",
    "计划": {
        "步骤": [{"设备": name, "动作": op, "值": None} for name, op in [("筒灯", "on"), ("射灯", "off")]],
        "保持原状": [],
    },
}


def complete(answer):
    def receive(_prompt, payload, schema, limit):
        if limit == 110:
            assert json.loads(payload) == {"原话": TEXT, "提到名字的灯": ["筒灯", "射灯"]}
            return json.dumps({"范围": "仅限点名", "片段": ""})
        assert json.loads(payload) == {"原句": "甲灯打开，乙灯和其他灯一起关"}
        assert not schema["additionalProperties"]
        assert limit == 64
        return answer if type(answer) is str else json.dumps(answer)

    return receive


@pytest.mark.parametrize(
    "answer",
    [
        {"摘录": "无", "范围": "有其他"},
        {"摘录": "其他灯", "范围": "仅点名"},
        {"摘录": "其余", "范围": "有其他"},
        {"摘录": "其他灯", "范围": "有其他"},
    ],
)
def test_neither_signal_can_override_the_other(answer):
    original = deepcopy(BASE)
    result = preview_extent.check(TEXT, original, complete=complete(answer))
    assert result["结果"] == "unverified_lamp_scope" and result["计划"] is None
    assert "其余灯" in web.render(result) and "打开筒灯" not in web.render(result)
    assert original == BASE


@pytest.mark.parametrize(
    "answer",
    [
        '{"摘录":"无","摘录":"无","范围":"仅点名"}',
        "null",
        "",
        {"摘录": " ", "范围": "仅点名"},
        {"摘录": False, "范围": "有其他"},
        {"摘录": "无", "范围": "仅点名", "more": True},
    ],
)
def test_malformed_results_never_show_the_plan(answer):
    checked = preview_extent.check(TEXT, BASE, complete=complete(answer))
    assert checked["结果"] == "local_review_failed" and checked["计划"] is None


def test_denying_a_satisfied_pair_clears_the_state_claim():
    def timeout(*_):
        raise TimeoutError

    saturated = BASE | {"计划": None, "结果": "verified_unchanged", "已核实灯态": ("射灯", False, "筒灯")}
    result = preview_extent.check(TEXT, saturated, complete=timeout)
    assert "已核实灯态" not in result and result["计划"] is None


def test_input_is_normalized_only_for_the_scope_question_and_untouched_elsewhere():
    confirm = complete({"摘录": "无", "范围": "仅点名"})
    checked = preview_extent.check(TEXT, BASE, complete=confirm)
    assert checked["计划"] == BASE["计划"] and checked["总耗时毫秒"] >= BASE["总耗时毫秒"]
    assert "其余灯核对" in checked["路径"]
    refused = BASE | {"计划": None, "结果": "unverified_plan"}
    assert preview_extent.check(TEXT, refused, complete=lambda *_: pytest.fail()) is refused
    assert preview_extent.check("打开射灯", BASE, complete=lambda *_: pytest.fail()) is BASE
    assert preview_extent.check(TEXT + "甲灯", BASE, complete=lambda *_: pytest.fail())["计划"] is None


def test_target_mismatch_rejected_before_inference():
    bad = deepcopy(BASE)
    bad["计划"]["步骤"].pop()
    assert preview_extent.check(TEXT, bad, complete=lambda *_: pytest.fail())["计划"] is None


@pytest.mark.parametrize(
    "raw,accepted",
    [
        ({"范围": "仅限点名", "片段": ""}, True),
        ({"范围": "仅限点名", "片段": "筒灯"}, True),
        ({"范围": "仅限点名", "片段": "摘录错误"}, False),
        ({"范围": "仅限点名", "片段": "  "}, False),
        ({"范围": "暂缓", "片段": ""}, False),
        ({"范围": "全体或剩余", "片段": "其他灯"}, False),
        ({"范围": "全体或剩余", "片段": ""}, False),
        ({"范围": "未知", "片段": ""}, False),
    ],
)
def test_original_names_can_veto_but_never_expand(raw, accepted):
    def answer(prompt, payload, schema, limit):
        if limit == 110:
            return json.dumps(raw)
        return complete({"摘录": "无", "范围": "仅点名"})(prompt, payload, schema, limit)

    result = preview_extent.check(TEXT, BASE, complete=answer)
    assert result["计划"] == (BASE["计划"] if accepted else None)


def test_build_keeps_review_dispatch_and_unchanged_modules(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/build_mentor_native.py"
    a = tmp_path / "prior.pyz"
    b = tmp_path / "candidate.pyz"
    for flag, out in [("--office-context-preview", a), ("--office-extent-preview", b)]:
        subprocess.run([sys.executable, "-I", "-B", str(script), flag, str(out)], check=True)
    with ZipFile(a) as old, ZipFile(b) as new:
        assert set(new.namelist()) == set(old.namelist()) | {
            "mentor/preview_extent.py",
            "mentor/preview_source.py",
        }
        assert [n for n in old.namelist() if old.read(n) != new.read(n)] == ["mentor/office_preview.py"]
        assert b"preview_extent.check(text, check(text, result))" in new.read("mentor/office_preview.py")
