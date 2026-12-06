import importlib.util
from pathlib import Path

import pytest

source = Path(__file__).resolve().parents[1] / "scripts/home_brightness_preview.py"
spec = importlib.util.spec_from_file_location("brightness", source)
brightness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(brightness)


def ref(reply):
    return reply["preview_home"], reply["preference_revision"]


def brighten(text, default, override):
    return "brighten_relative", 450


def test_model_attribution_requires_an_actual_score():
    demo = brightness.BrightnessPreview(":memory:")
    try:
        previous = None
        for text in ("开始亮度测试", "查看亮度偏好", "以后我说一点，只加 5 个百分点", "确认保存"):
            result = demo.run(text, previous, lambda *args: pytest.fail("unexpected model call"))
            assert result["decision_source"] == "local_demo_workflow"
            assert result["model"] is None and result["model_action"] is None
            previous = ref(result)
        scored = demo.run("把灯调亮一点", previous, brighten)
        assert scored["model"] == "home-decision-9b" and scored["model_action"] == "brighten_relative"
    finally:
        demo.db.close()


def test_two_homes_override_then_confirm_and_reopen(tmp_path):
    path = tmp_path / "demo.sqlite3"
    demo = brightness.BrightnessPreview(path)
    first = ref(demo.run("开始亮度测试", None, brighten))
    second = ref(demo.run("开始亮度测试", None, brighten))
    assert first != second
    for text, target in (("把灯调亮一点", 50), ("这次只加五个百分点", 45), ("把灯调亮一点", 50)):
        out = demo.run(text, first, brighten)
        assert out["proposed_call"]["nodes"][0]["set"] == {"l": target}
        assert out["default_step_pp"] == 10 and out["executed"] is False
    proposal = demo.run("以后我说一点，只加 5 个百分点", first, brighten)
    assert (proposal["default_step_pp"], proposal["pending_step_pp"]) == (10, 5)
    assert demo.run("确认保存", first, brighten)["status"] == "stale_preference"
    assert demo.run("确认保存", second, brighten)["status"] == "no_pending_change"
    saved = demo.run("确认保存", ref(proposal), brighten)
    assert saved["status"] == "preference_saved" and saved["pending_step_pp"] is None
    demo.db.close()
    reopened = brightness.BrightnessPreview(path)
    assert reopened.run("把灯调亮一点", ref(saved), brighten)["target_brightness_pct"] == 45
    assert reopened.run("把灯调亮一点", second, brighten)["target_brightness_pct"] == 50
    reopened.db.close()


def test_model_disagreement_no_proposal_and_clamp():
    demo = brightness.BrightnessPreview(":memory:")
    home = ref(demo.run("开始亮度测试", None, brighten))
    out = demo.run("这次只加 75 个百分点", home, lambda *args: ("keep", 1))
    assert out["proposed_call"] is None and out["model_action"] == "keep" and not out["model_agrees"]
    assert out["target_brightness_pct"] == 100 and out["target_source"] == "demo_workflow"
    out = demo.run("这次只加 75 个百分点", home, brighten)
    assert out["requested_step_pp"] == 75 and out["target_brightness_pct"] == 100
    assert out["default_step_pp"] == 10
    proposal = demo.run("以后默认加十二个点", home, brighten)
    cancelled = demo.run("取消保存", ref(proposal), brighten)
    assert cancelled["pending_step_pp"] is None and cancelled["default_step_pp"] == 10
    demo.db.close()


@pytest.mark.parametrize(
    "text",
    [
        "不要调亮一点",
        "这次只加 101 个百分点",
        "以后加 5 这次加 7",
        "请把两盏灯都调亮一点",
        "这次只加 -5",
        "以后默认加零",
    ],
)
def test_unsupported_or_ambiguous_request_has_no_effect(text):
    demo = brightness.BrightnessPreview(":memory:")
    home = ref(demo.run("开始亮度测试", None, brighten))
    out = demo.run(text, home, lambda *args: pytest.fail("unexpected model call"))
    assert out["status"] == "clarify" and out["default_step_pp"] == 10 and out["pending_step_pp"] is None
    demo.db.close()
