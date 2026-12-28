"""A timing or scope veto can stop a preview, never originate one."""

import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

from ldm.mentor import preview_context, web

TEXT = "稍后请开筒灯，灯带1照旧"


def result(already=False):
    data = {"总耗时毫秒": 75, "结果": "verified", "路径": "本地", "实物写入": False, "云端调用": False}
    if already:
        return data | {"计划": None, "已核实灯态": ("筒灯", True, "灯带1"), "结果": "verified_unchanged"}
    plan = {"步骤": [{"设备": "筒灯", "动作": "on", "值": None}], "保持原状": ["灯带1"]}
    return data | {"计划": plan}


@pytest.mark.parametrize("already", [False, True])
@pytest.mark.parametrize(
    "span, timing, allow",
    [
        ("无", "默认", True),
        ("无", "立即", True),
        ("稍后", "另有要求", False),
        ("稍后", "默认", False),
        ("根本没写", "立即", False),
        ("无", "另有要求", False),
    ],
)
def test_time_review_can_veto_both_actions_and_claims_about_the_current_state(already, span, timing, allow):
    seen = []

    def complete(prompt, source, schema, limit):
        seen.append(json.loads(source))
        return json.dumps({"时间": span, "时机": timing})

    raw = result(already)
    checked = preview_context.check(TEXT, raw, complete=complete)
    assert seen == [{"原句": "稍后请开物件，物件照旧"}]
    assert checked["总耗时毫秒"] >= 75
    if allow:
        assert checked["计划"] == raw["计划"] and checked["结果"] == raw["结果"]
    else:
        assert checked["计划"] is None and "已核实灯态" not in checked
        assert checked["结果"] == "unverified_plan"
        assert "已开启" not in web.render(checked) and "打开筒灯" not in web.render(checked)
    assert result(already) == raw


@pytest.mark.parametrize(
    "response", ['{"时间":"无","时间":"无","时机":"默认"}', "[]", "not json", '{"时间":1,"时机":"默认"}']
)
def test_context_cannot_be_guessed_from_invalid_or_ambiguous_input(response):
    for text in (TEXT, "筒灯打开"):
        answer = preview_context.check(text, result(), complete=lambda *_: response)
        assert answer["结果"] == "local_review_failed" and answer["计划"] is None


def test_timeout_suppresses_immediate_plan_and_real_now_is_allowed():
    def timeout(*args):
        raise TimeoutError

    assert preview_context.check(TEXT, result(), complete=timeout)["计划"] is None
    current = preview_context.check(
        "现在开筒灯，灯带1照旧", result(), complete=lambda *_: '{"时间":"现在","时机":"立即"}'
    )
    assert current["计划"] == result()["计划"]


def test_other_paths_do_not_contact_the_reviewer():
    def unused(*args):
        pytest.fail("an out-of-scope request reached the checker")

    declined = {"计划": None, "结果": "local_only"}
    single = result()
    single["计划"]["保持原状"] = []
    for untouched in [declined, single]:
        assert preview_context.check(TEXT, untouched, complete=unused) is untouched
    for kind in ("bright", "delay_on", "read"):
        item = result()
        item["计划"]["步骤"][0]["动作"] = kind
        assert preview_context.check(TEXT, item, complete=unused) is item


def test_trial_bundle_changes_only_the_synthetic_entry(tmp_path):
    builder = Path(__file__).resolve().parents[1] / "scripts" / "build_mentor_native.py"
    for variant in ("joint", "context"):
        subprocess.run(
            [sys.executable, "-B", str(builder), f"--office-{variant}-preview", str(tmp_path / variant)],
            check=True,
            capture_output=True,
        )
    with ZipFile(tmp_path / "joint") as previous, ZipFile(tmp_path / "context") as current:
        hook = "mentor/office_preview.py"
        assert set(current.namelist()) == {*previous.namelist(), "mentor/preview_context.py"}
        assert [f for f in previous.namelist() if current.read(f) != previous.read(f)] == [hook]
        assert b"web.render(check(text, result))" in current.read(hook)
        assert b"native_power.serve(io.BytesIO(raw), sink)" in current.read(hook)
