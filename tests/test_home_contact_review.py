from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def review(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from home_contact_review import _review_channel

    return _review_channel


def fixture(closed=False, online=True):
    return {
        "observed_at": "2026-01-01T00:00:00+00:00",
        "devices": [
            {"label": "A", "product_type": 13, "online": online, "state": {"channel_power": {"1": closed}}},
            {"label": "B", "product_type": 7, "online": True, "state": {"channel_power": {"2": True}}},
            {"label": "C", "product_type": 3, "online": True, "state": {"power": True}},
        ],
    }


@pytest.mark.parametrize("name,channel,action,before", [
    ("A", "1", "close_contact", False),
    ("B", "2", "open_contact", True),
])
def test_only_model_selects_room_device_channel_and_direction(review, name, channel, action, before):
    text = "  arbitrary wording and punctuation。\n"
    snapshot = fixture()
    saved = deepcopy(snapshot)

    def batch(specs, role):
        assert role == "default"
        assert len(specs) == 3
        assert all(state.get("员工原话", state.get("用户原话")) == text for state, _, _ in specs)
        assert list(specs[1][0]["设备"]) == ["A", "B", "C"]
        assert "6" in specs[2][2] and "multiple" in specs[2][2]
        return iter([False, name, channel]), 123

    def choose(context, question, options):
        assert context == {"user_request": text, "device": name, "channel": int(channel),
                           "current_contact": "闭合" if before else "断开"}
        assert "keep" in options and "clarify" in options
        return action, 7

    assert review(text, snapshot, batch, choose) == {
        "action": action, "target": name, "channel": int(channel), "before": before, "inference_ms": 130,
    }
    assert snapshot == saved


@pytest.mark.parametrize("selection", [
    (True, "A", "1"), (0, "A", "1"), (False, "C", "1"), (False, "X", "1"),
    (False, "A", "2"), (False, "A", "multiple"), (False, "A", "outside"),
    (False, "A", "missing"), (False, "A", "7"), (False, "A", 1),
])
def test_unclear_scope_or_unavailable_channel_has_no_direction_call(review, selection):
    result = review("any", fixture(), lambda *_: (selection, 13), lambda *_: pytest.fail("unexpected direction call"))
    assert result == {"action": "clarify", "inference_ms": 13}


@pytest.mark.parametrize("closed,online", [(None, True), (True, False), (False, None)])
def test_unknown_contact_state_and_offline_devices_decline(review, closed, online):
    result = review("any", fixture(closed, online), lambda *_: ((False, "A", "1"), 2),
                    lambda *_: pytest.fail("unexpected direction call"))
    assert result["action"] == "clarify"


@pytest.mark.parametrize("answer,expected", [
    ("open_contact", "keep"), ("keep", "keep"), ("clarify", "clarify"), ("bad", "clarify"),
])
def test_never_reverse_or_invent_a_change(review, answer, expected):
    result = review("any", fixture(), lambda *_: ((False, "A", "1"), 4), lambda *_: (answer, 8))
    assert result["inference_ms"] == 12
    assert result["action"] == expected


@pytest.mark.parametrize("purpose,operation", [
    ("help", "channel_write"), ("rule", "rule"), ("read", "sensor_or_channel"),
    ("operate", "named_power"), ("hold", "hold"), ("operate", None),
])
def test_scoped_operation_must_be_immediate_contact_command(review, purpose, operation):
    import home_contact_review
    from types import SimpleNamespace

    scorer = SimpleNamespace(request_purpose=lambda text: {
        "purpose": purpose, "operation": operation, "inference_ms": 53,
    })
    result = home_contact_review.review_contact("original", fixture(), scorer)
    assert result == {"action": "clarify", "inference_ms": 53}


def test_purpose_and_device_review_receive_same_raw_input(review):
    import home_contact_review

    raw = "  Arbitrary words.。\n"

    class Scorer:
        def request_purpose(self, text):
            assert text == raw
            return {"purpose": "operate", "operation": "channel_write", "inference_ms": 105}

        def option_votes(self, specs, role):
            assert all(raw in state.values() for state, _, _ in specs)
            return [False, "B", "2"], 204

        def choose(self, state, question, actions, *, require_full_input):
            assert require_full_input and state["user_request"] == raw
            assert state["channel"] == 2 and state["current_contact"] == "闭合"
            assert len(question["options"]) == len(actions)
            return "open_contact", 81

    assert home_contact_review.review_contact(raw, fixture(), Scorer()) == {
        "action": "open_contact", "before": True, "channel": 2, "inference_ms": 390, "target": "B",
    }
