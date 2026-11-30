import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "preview", Path(__file__).resolve().parents[1] / "scripts/home_decision_provider.py"
)
preview = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preview)


def test_decision_uses_current_text_verbatim():
    assert (
        preview.last_user_text(
            [
                {"role": "user", "content": "旧请求"},
                {"role": "assistant", "content": "旧建议"},
                {"role": "user", "content": [{"type": "text", "text": "这次开灯"}]},
            ]
        )
        == "这次开灯"
    )


@pytest.mark.parametrize(
    "messages",
    [
        [],
        [{"role": "tool", "content": "on"}],
        [{"role": "user", "content": [{"type": "image_url"}]}],
        [{"role": "user", "content": [{"type": "text", "text": "开灯"}, {"type": "text"}]}],
        [{"role": "user", "content": "a" * 513}],
    ],
)
def test_unusable_turn_rejected(messages):
    with pytest.raises(ValueError):
        preview.last_user_text(messages)


@pytest.mark.parametrize("power", [True, False])
def test_observed_power_goes_into_scorer_without_fixture_state(power):
    scorer = object.__new__(preview.Scorer)
    scorer.state = {"property_schema": {}, "decision_rules": {}}
    scorer.question, scorer.actions = {}, ["turn_on", "keep"]
    seen = []

    def choose(state, question, actions):
        seen.append(state)
        return ("keep" if state["devices"][0]["properties"]["p"] else "turn_on"), 17

    scorer.choose = choose
    text = "打开办公室演示灯"
    observation = {
        "role": "system",
        "content": preview.OBSERVATION_PREFIX + json.dumps({"online": True, "power": power}),
    }
    turn = {"role": "user", "content": text}
    result = scorer.observed_power(text, preview.read_observation([observation, turn]))
    assert seen[0]["user_request"] == text and result["power_before"] is power
    assert result["mode"] == "advice" and result["executed"] is False
    assert (
        "proposed_call" not in result and preview.read_observation([{**observation, "role": "user"}]) is None
    )
    with pytest.raises(ValueError):
        preview.read_observation([observation, observation, turn])
