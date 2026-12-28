"""The additional named check is strictly a veto on a proposed preservation."""

import json
import runpy
import zipfile
from pathlib import Path

import pytest

from ldm.mentor import pair_coverage, pair_review, pair_state
from ldm.mentor.power_review import SCOPE_REVIEW

TEXT = "关闭射灯，筒灯要亮着"
OFF = {"op": "off", "value": None}
KEEP = {"op": "preserve", "value": None}
ON = {"op": "on", "value": None}
REFUSE = {"source": "independent_pair", "reason": "incomplete"}


def recommendation(goal):
    return {"source": "independent_pair", "goals": {"射灯": OFF, "筒灯": goal}}


@pytest.mark.parametrize(
    "suffix,judgment,accepted",
    [("需要点亮", "要开", False), ("随它原样", "原样", True), ("情况不明", "不明", False)],
)
def test_full_review_when_both_views_and_coverage_propose_preserve(suffix, judgment, accepted):
    text = f"请关闭射灯，筒灯{suffix}"
    checks = []

    def complete(prompt, source, schema, limit):
        if prompt == pair_state.PROMPT:
            checks.append(schema["required"])
            return json.dumps({"对筒灯的要求": judgment})
        assert json.loads(source)["原话"] == text
        by_prompt = {
            SCOPE_REVIEW: {"地点": "默认"},
            pair_review.ORDER_PROMPT: {"时序判断": "没有时序词"},
            pair_coverage.SPEECH: {"类别": "请求"},
            pair_coverage.PROMPT: {"类别": pair_coverage.KEEP},
            pair_review.PROMPT + pair_coverage.PAIR_CLARIFICATION: {
                "涉及设备": ["射灯", "筒灯"],
                "形式": "立即调整",
                "灯带1": "未提及",
                "灯带2": "未提及",
                "射灯": "关闭",
                "筒灯": "保持",
            },
        }
        return json.dumps(by_prompt[prompt])

    def roles(data):
        # Use aliases in order of mention, without assuming a particular alias assignment.
        first, second = sorted(data["targets"], key=data["instruction"].index)
        return json.dumps(
            dict(
                request_id=data["request_id"],
                steps=[dict(target=first, action="off", value=None)],
                preserve=[second],
            )
        )

    def score(schema, frame, raw):
        assert (schema, frame, raw) == ("request.purpose", {}, text)
        return dict(
            mode="advice", model="home-decision-9b", executed=False, inference_ms=1, purpose="operate"
        )

    result = pair_state.evaluate_complete(text, complete=complete, score=score, roles=roles)
    assert checks == [["对筒灯的要求"]]
    assert result == (recommendation(KEEP) if accepted else REFUSE)


@pytest.mark.parametrize("label", ["要开", "要关", "原样", "不明"])
def test_second_view_never_changes_the_action_or_reads_the_current_state(monkeypatch, label):
    asked = []
    suggestion = recommendation(KEEP)

    def vote(system, raw, schema, limit):
        assert system == pair_state.PROMPT
        assert raw == f"原话：{TEXT}\n只回答关于「筒灯」的问题。"
        assert schema["required"] == ["对筒灯的要求"]
        assert not schema["additionalProperties"] and limit == 42
        assert schema["properties"]["对筒灯的要求"]["enum"] == ["要开", "要关", "原样", "不明"]
        asked.append(label)
        return json.dumps({"对筒灯的要求": label})

    def review(text, complete, **kwargs):
        assert text == TEXT and complete is vote and not kwargs
        return suggestion

    monkeypatch.setattr(pair_review, "evaluate_complete", review)
    answer = pair_state.evaluate_complete(TEXT, complete=vote)
    assert asked == [label] and suggestion == recommendation(KEEP)
    assert answer == (suggestion if label == "原样" else REFUSE)


@pytest.mark.parametrize(
    "reply", [recommendation(ON), REFUSE, {"source": "independent_pair", "reason": "order"}]
)
def test_no_extra_round_for_two_switches_or_a_refusal(monkeypatch, reply):
    monkeypatch.setattr(pair_review, "evaluate_complete", lambda *args, **kwargs: reply)
    result = pair_state.evaluate_complete(TEXT, complete=lambda *_: pytest.fail("unexpected inference"))
    assert result is reply


@pytest.mark.parametrize(
    "answer",
    [
        '{"对筒灯的要求":"原样","对筒灯的要求":"要开"}',
        '{"对射灯的要求":"原样"}',
        '{"对筒灯的要求":"原样","extra":1}',
        '{"对筒灯的要求":"hold"}',
        "[]",
    ],
)
def test_unbound_or_malformed_answers_never_return_a_plan(monkeypatch, answer):
    monkeypatch.setattr(pair_review, "evaluate_complete", lambda *a, **kw: recommendation(KEEP))
    with pytest.raises(ValueError):
        pair_state.evaluate_complete(TEXT, complete=lambda *_: answer)


def test_missing_result_does_not_fall_back_to_the_previous_plan(monkeypatch):
    def fail(*args):
        raise TimeoutError

    monkeypatch.setattr(pair_review, "evaluate_complete", lambda *a, **kw: recommendation(KEEP))
    with pytest.raises(TimeoutError):
        pair_state.evaluate_complete(TEXT, complete=fail)
    for target in ["灯带2", "吊灯"]:
        with pytest.raises(ValueError, match="unknown_state_target"):
            pair_state._judge(TEXT, target, fail)


def test_state_study_installs_a_separate_veto_and_retains_the_complete_review(tmp_path):
    script = Path(__file__).parents[1] / "scripts/build_mentor_native.py"
    build = runpy.run_path(str(script))["build"]
    base = tmp_path / "stable.pyz"
    trial = tmp_path / "extra.pyz"
    build(base, stability_study=True)
    digest = build(trial, state_study=True)
    assert digest == build(tmp_path / "again.pyz", state_study=True)
    with zipfile.ZipFile(base) as baseline, zipfile.ZipFile(trial) as bundle:
        assert set(bundle.namelist()) == set(baseline.namelist()) | {"mentor/pair_state.py"}
        assert bundle.read("mentor/pair_state.py").decode() == Path(pair_state.__file__).read_text(
            encoding="utf8"
        )
        for name in baseline.namelist():
            original = baseline.read(name)
            if name == "mentor/native_power.py":
                original = original.replace(
                    b"from .pair_review import evaluate_complete",
                    b"from .pair_state import evaluate_complete",
                )
            assert bundle.read(name) == original
    for option in ("stability_study", "pair_study"):
        with pytest.raises(ValueError, match="multiple_studies"):
            build(tmp_path / "mixed.pyz", state_study=True, **{option: True})
