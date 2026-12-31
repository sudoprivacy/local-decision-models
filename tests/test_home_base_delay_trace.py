"""Attribution uses the original dual scorer questions, even when it stops."""

from copy import deepcopy
from dataclasses import replace

import pytest
from test_home_base_delay_local import api as api
from test_home_base_delay_local import setup_replay
from test_home_base_delay_local import source as source


@pytest.fixture
def recorder(api, source, tmp_path):
    import home_base_delay_trace as trace

    def start(eligible=True, choices=(1, 3, 1, 3)):
        seen = []

        def builder(path, pin, *, score, **opts):
            contract = trace.Source(opts["parent"], opts["training"], opts["digest"], pin, opts["contrast"])

            def record(batch):
                probs, elapsed = score(batch)
                seen.append((batch, probs))
                return probs, elapsed

            original = api.build(path, pin, score=record, **opts)

            def compare(text):
                raw = original(text)
                batch, probs = seen.pop()
                note = trace.observe(source, text, raw, batch, probs)
                return raw, note, contract

            return compare

        return setup_replay(api, tmp_path, source, builder=builder, positive=eligible, choices=choices)

    return start


def expected():
    step = dict(device="窗灯", operation="delay_on", seconds=10)
    return dict(route="delay", steps=[step], preserve=["圆灯"])


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("text", ["十秒后开窗灯，圆灯保持", "十秒后开甲号灯1，甲号灯10保持"])
def test_trace_only_observes_one_real_score_batch(recorder, source, enabled, text):
    import home_base_delay_trace as trace

    compare, calls, head = recorder(enabled)
    raw, note, config = compare(text)
    assert len(calls) == 1 and not head._forward_pre_hooks
    original = deepcopy(raw)
    stat = trace.diagnose(source, text, raw, note, expected(), source=config)
    assert len(note[0][-1]) == (0 if "窗灯" in text else 2)
    assert note[0][1] == ["once", "once"]
    stage = "proposed" if enabled else "scope"
    outcome = "exact" if enabled else "other_miss"
    assert stat["members", stage, "match"] == 1
    assert stat["outcome", outcome, stage] == stat["purpose", outcome, "once"] == 1
    assert raw == original and "窗灯" not in repr(stat) and text not in repr(stat)
    assert len(calls) == 1


def test_eligible_with_two_actions_is_not_a_single_delay(recorder, source):
    import home_base_delay_trace as trace

    text = "十秒后开窗灯，圆灯保持"
    raw, note, config = recorder(choices=(1, 2))[0](text)
    assert raw["eligible"]
    stat = trace.diagnose(source, text, raw, note, expected(), source=config)
    assert stat["members", "members_or_binding", "mismatch"] == 1
    assert stat["outcome", "other_miss", "members_or_binding"] == 1


def test_feature_control_is_not_a_power_request(recorder, source):
    import home_base_delay_trace as trace

    text = "过十秒打开窗灯的感光模式，圆灯不变"
    raw, note, config = recorder()[0](text)
    stat = trace.diagnose(source, text, raw, note, None, source=config)
    assert stat["purpose", "unexpected_write", "once"] == 1
    assert stat["outcome", "unexpected_write", "proposed"] == 1


@pytest.mark.parametrize("choices,shape", [((1, 3), "power_shape"), ((1, 2), "other_shape")])
def test_count_risk_without_assembling_a_rejected_plan(api, recorder, source, monkeypatch, choices, shape):
    import home_base_delay_trace as trace

    def forbidden(*args):
        pytest.fail("must not revive an ineligible proposal")

    monkeypatch.setattr(api, "_plan", forbidden)
    text = "过十秒打开窗灯的感光模式，圆灯不变"
    raw, note, config = recorder(eligible=False, choices=choices)[0](text)
    stat = trace.diagnose(source, text, raw, note, None, source=config)
    assert stat["withheld", "pass", shape] == 1
    assert stat["outcome", "pass", "scope"] == 1
    assert all(not v["steps"] for v in raw["proposals"].values())


@pytest.mark.parametrize(
    "change",
    [
        "text",
        "answers",
        "digest",
        "scope",
        "extra",
        "order",
        "raw",
        "eligibility",
        "target",
        "value",
        "origin",
    ],
)
def test_binding_to_text_plan_and_actual_choices(api, source, recorder, change):
    import home_base_delay_trace as trace

    text = "十秒后开甲号灯1，甲号灯10保持"
    raw, obs, config = recorder()[0](text)
    label = expected()
    if change == "text":
        text += "呢"
    elif change == "answers":
        obs[0][1][0] = "other"
    elif change == "digest":
        config = replace(config, digest="1" * 64)
    elif change == "scope":
        obs[0][1][0] = "unknown"
    elif change == "extra":
        obs[0][3].clear()
    elif change == "order":
        obs[0][3].reverse()
    elif change == "raw":
        obs[0][2][0] = None
    elif change == "eligibility":
        raw["eligible"] = False
    elif change == "target":
        label["preserve"] = []
    elif change == "value":
        label["steps"][0]["seconds"] = 11
    else:
        obs[0][0] = "0" * 64
    if change != "answers":
        obs[1] = api.sha(api.encoded(obs[0]))
    with pytest.raises(ValueError):
        trace.diagnose(source, text, raw, obs, label, source=config)


def test_wrong_question_order_even_with_valid_probabilities(recorder, source):
    import home_base_delay_trace as trace

    text = "十秒后开窗灯，圆灯保持"
    raw, _, _ = recorder()[0](text)
    groups, _, _ = trace._questions(source, text)
    batch = [(r["state"], r["question"]) for group in groups for r in group]
    probs = [[1.0] + [0.0] * (len(q["options"]) - 1) for _, q in batch]
    with pytest.raises(ValueError, match="wrong_delay_questions"):
        trace.observe(source, text, raw, batch[::-1], probs)
