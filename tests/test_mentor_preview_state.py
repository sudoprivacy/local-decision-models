"""Synthetic contract checks. No network access, history or gateway writes."""

import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

from ldm.mentor import nine_wire, pair_coverage, preview, preview_state
from ldm.mentor.privacy import Context, Rejected

ROOT = Path(__file__).resolve().parents[1]


def build(output, flag):
    return subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts/build_mentor_native.py"), flag, str(output)],
        check=True,
        capture_output=True,
    )


def test_trial_changes_only_the_synthetic_caller(tmp_path):
    current, trial = tmp_path / "office.pyz", tmp_path / "trial.pyz"
    build(current, "--office-preview")
    build(trial, "--preview-state-study")
    with ZipFile(current) as orig, ZipFile(trial) as test:
        assert set(test.namelist()) - set(orig.namelist()) == {"mentor/preview_state.py"}
        assert [k for k in orig.namelist() if orig.read(k) != test.read(k)] == ["mentor/office_preview.py"]
        assert (
            test.read("mentor/preview_state.py")
            == (ROOT / "src/ldm/mentor/preview_state.py").read_text(encoding="utf8").encode()
        )
        assert b"probe = wrap" in test.read("mentor/office_preview.py")
    # No real model, browser, or SSH connection required to check invalid input.
    result = subprocess.run(
        [sys.executable, "-I", "-B", str(trial)],
        input=b'{"synthetic_preview":true}\n',
        capture_output=True,
        check=True,
    )
    assert json.loads(result.stdout) == {"error": "unavailable"}


def scorer(named, alias, effect, *, override=None):
    def complete(system, text, schema, limit):
        if system == preview_state.ALIAS:
            assert not any(n in text for n in nine_wire.LAMPS)
            assert set(schema["required"]) == set(preview_state.TAGS)
            return json.dumps(dict(zip(preview_state.TAGS, alias, strict=True)))
        if system == pair_coverage.PROMPT:
            return json.dumps({"类别": effect})
        assert system.endswith(preview_state.TARGET)
        response = {n: named.get(n, "未提及") for n in nine_wire.LAMPS}
        response.update({"涉及设备": list(named), "形式": "立即调整"})
        return json.dumps(response | (override or {}))

    return complete


def check(text, complete):
    ctx = Context("lab", "test", "v1", nine_wire.LAMPS, True, False)
    review = preview._LocalReview(text, ctx)
    try:
        answer = preview_state.review(text, review.payload(ctx), complete=complete)
        return preview.display(review.consume(answer, ctx, lambda p: preview._bound_values(text, p)))
    finally:
        review.close()


@pytest.mark.parametrize(
    ("other", "category", "preserved", "count"),
    [("必须亮", "开关", [], 2), ("禁止改动", "保留", ["灯带1"], 1)],
)
def test_final_state_and_preservation_are_distinct(other, category, preserved, count):
    # Mention order is the reverse of catalog order.
    complete = scorer({"射灯": "必须灭", "灯带1": other}, ["必须灭", other], category)
    result = check("射灯与灯带1", complete)
    assert result["保持原状"] == preserved
    assert len(result["步骤"]) == count
    assert result["步骤"][0] == {"设备": "射灯", "动作": "off", "值": None}
    if count == 2:
        assert result["步骤"][1] == {"设备": "灯带1", "动作": "on", "值": None}


def test_original_value_belongs_to_the_same_target_in_both_views():
    complete = scorer({"灯带1": "必须灭", "筒灯": "指定亮度"}, ["指定亮度", "必须灭"], "百分比")
    assert check("筒灯亮度42%，灯带1关闭", complete)["步骤"] == [
        {"设备": "筒灯", "动作": "bright", "值": 42},
        {"设备": "灯带1", "动作": "off", "值": None},
    ]


@pytest.mark.parametrize(
    "change",
    [
        {"涉及设备": ["射灯", "灯带1", "其他"]},
        {"涉及设备": ["射灯", "射灯"]},
        {"涉及设备": None},
        {"形式": "不能并行执行"},
        {"筒灯": "必须亮"},
        {"射灯": "不能确定"},
        {"灯带1": "保持"},
        {"其他": "开"},
    ],
)
def test_context_or_scope_mismatch_produces_no_plan(change):
    complete = scorer({"射灯": "必须灭", "灯带1": "必须亮"}, ["必须灭", "必须亮"], "开关", override=change)
    with pytest.raises(ValueError):
        check("射灯与灯带1", complete)


@pytest.mark.parametrize(
    ("labels", "category"),
    [
        (["必须亮", "必须灭"], "开关"),
        (["必须灭", "禁止改动"], "保留"),
        (["必须灭", "必须亮"], "其他"),
        (["必须灭", "必须亮"], "保留"),
    ],
)
def test_alias_disagreement_or_incomplete_effects_are_vetoes(labels, category):
    with pytest.raises(Rejected):
        check("射灯与灯带1", scorer({"射灯": "必须灭", "灯带1": "必须亮"}, labels, category))


def test_single_power_delay_and_multiple_literals_use_original_probe():
    def original(kind, data):
        return kind, data

    wrapped = preview_state.wrap("模拟", original)
    assert wrapped("nine", "原话") == ("nine", "原话")
    for targets, values in [
        (["灯K"], []),
        (["灯K", "灯L"], ["时长X"]),
        (["灯K", "灯L"], ["亮度值Z", "亮度值Y"]),
    ]:
        packet = dict(targets=targets, values=values, local_review=True)
        assert wrapped("teacher", packet) == ("teacher", packet)


def test_one_pass_alias_replacement_even_for_swapped_names():
    payload = dict(instruction="灯B灯A亮度值G", targets=["灯B", "灯A"], values=["亮度值G"])
    assert preview_state._canonical(payload) == "灯A灯B亮度值X%"
