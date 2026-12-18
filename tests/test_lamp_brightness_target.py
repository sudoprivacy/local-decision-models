"""Ground already-scored brightness proposals without inferring a replacement target."""

from types import SimpleNamespace

import pytest
from home_decision_provider import Scorer
from home_lamp_name_context import review_brightness_target

LAMPS = [
    dict(label="lamp1", product_type=3, display_name="洗墙灯1"),
    dict(label="lamp2", product_type=3, display_name="洗墙灯12"),
    dict(label="lamp3", product_type=3, display_name="壁灯"),
    dict(label="lamp4", product_type=3, display_name="阅读壁灯"),
]
ADVICE = dict(mode="advice", model="test", executed=False, observed_at="time", inference_ms=176,
              action="brighten", target="lamp1", room_brightness={"before": 40, "goal": 50})


@pytest.mark.parametrize("raw", ["把洗墙灯12调亮", "洗墙灯先关掉，壁灯调亮一些", "请调亮阅读壁灯"])
@pytest.mark.parametrize("action", ["dim", "brighten"])
def test_mismatch_removes_every_control_field(raw, action):
    original = {**ADVICE, "action": action, "proposed_call": {"node": 1}}
    verdict = review_brightness_target(original, raw, LAMPS)
    assert verdict == dict(mode="advice", model="test", executed=False, observed_at="time", inference_ms=176,
                           action="clarify", target=None)
    assert original["target"] == "lamp1" and "room_brightness" in original


@pytest.mark.parametrize("raw", ["那盏灯再亮一点", "调亮洗墙灯1", "调亮洗墙灯123", "调亮洗墙灯1，壁灯别动"])
def test_no_single_contradiction_preserves_original(raw):
    assert review_brightness_target(ADVICE, raw, LAMPS) is ADVICE


def test_longest_known_name_and_alias_overlap():
    proposal = {**ADVICE, "target": "lamp4"}
    assert review_brightness_target(proposal, "调亮阅读壁灯", LAMPS) is proposal
    duplicate = dict(label="lamp5", product_type=3, display_name="壁灯")
    assert review_brightness_target(ADVICE, "调亮壁灯", LAMPS + [duplicate]) is ADVICE
    for invalid in ({"target": "unknown"}, {"executed": None}, {"mode": "control"}, {"members": ["lamp1"]}):
        with pytest.raises(ValueError, match="single unexecuted"):
            review_brightness_target({**ADVICE, **invalid}, "调亮壁灯", LAMPS)


@pytest.mark.parametrize("enabled", [True, False])
def test_provider_checks_after_scoring_with_raw_text(monkeypatch, enabled):
    import home_room_request_purpose

    raw = "  关掉洗墙灯，壁灯再调亮些。  "
    calls = []

    def select(text, room, *args, **kwargs):
        calls.append((text, room["devices"]))
        return {k: ADVICE[k] for k in ("action", "target", "room_brightness", "inference_ms")}

    monkeypatch.setattr(home_room_request_purpose, "select_purpose_action", select)
    scorer = object.__new__(Scorer)
    scorer.args = SimpleNamespace(score_request_purpose=True, review_brightness_target=enabled)
    result = scorer.observed_room(raw, dict(devices=LAMPS, observed_at="time", completed_power_changes=[],
                                            latest_change=None))
    assert calls == [(raw, LAMPS)]
    assert result["action"] == ("clarify" if enabled else "brighten")
    assert result["target"] == (None if enabled else "lamp1")
    assert result["executed"] is False and ("room_brightness" in result) != enabled
