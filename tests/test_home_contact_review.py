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
        assert len(specs) == 5
        assert all(state.get("员工原话", state.get("用户原话")) == text for state, _, _ in specs)
        assert list(specs[0][2]) == ["A", "B", None]
        assert "6" in specs[1][2] and "multiple" in specs[1][2]
        return iter([name, channel, True, True, "contact"]), 123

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
    group, target, part = selection
    decision = [target, part, group is False, group is False, "contact"]
    result = review("any", fixture(), lambda *_: (decision, 13), lambda *_: pytest.fail("unexpected direction call"))
    assert result == {"action": "clarify", "inference_ms": 13}


@pytest.mark.parametrize("text", ["先闭合A第1路触点，再断开", "把A第1路触点闭合一下，随后恢复原样", "闭合A第1路触点并关灯"])
def test_one_address_does_not_authorize_part_of_a_sequence(review, text):
    def batch(specs, role):
        raw, question, options = specs[2]
        assert raw == {"用户原话": text}
        assert "一次" in question and "返回原状" in options[False]
        return ["A", "1", False, True, "contact"], 23

    result = review(text, fixture(), batch, lambda *_: pytest.fail("partial operation"))
    assert result == {"action": "clarify", "inference_ms": 23}


@pytest.mark.parametrize("closed,online", [(None, True), (True, False), (False, None)])
def test_unknown_contact_state_and_offline_devices_decline(review, closed, online):
    result = review("any", fixture(closed, online), lambda *_: (("A", "1", True, True, "contact"), 2),
                    lambda *_: pytest.fail("unexpected direction call"))
    assert result["action"] == "clarify"


@pytest.mark.parametrize("answer,expected", [
    ("open_contact", "keep"), ("keep", "keep"), ("clarify", "clarify"), ("bad", "clarify"),
])
def test_never_reverse_or_invent_a_change(review, answer, expected):
    result = review("any", fixture(), lambda *_: (("A", "1", True, True, "contact"), 4), lambda *_: (answer, 8))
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
            return ["B", "2", True, True, "contact"], 204

        def choose(self, state, question, actions, *, require_full_input):
            assert require_full_input and state["user_request"] == raw
            assert state["channel"] == 2 and state["current_contact"] == "闭合"
            assert len(question["options"]) == len(actions)
            return "open_contact", 81

    assert home_contact_review.review_contact(raw, fixture(), Scorer()) == {
        "action": "open_contact", "before": True, "channel": 2, "inference_ms": 390, "target": "B",
    }


@pytest.mark.parametrize("identity", ["A", "B"])
def test_model_spelling_is_bound_by_gateway_registration(review, identity):
    import home_contact_review as contact

    room = fixture()
    room["devices"][0]["display_name"] = "relay-two"
    room["devices"][1]["display_name"] = "relay-one"
    alias, part = ("relay-two", "1") if identity == "A" else ("relay-one", "2")
    raw = f"  {alias}, please  "
    def votes(questions, role):
        assert all(raw in state.values() for state, _, _ in questions)
        assert set(questions[0][2]) == {"A", "B", "relay-one", "relay-two", None}
        return [alias, part, True, True, "contact"], 8

    action = "close_contact" if identity == "A" else "open_contact"
    result = contact.contact_in_room(raw, room, votes, lambda *_: (action, 5))
    assert result == {"target": identity, "action": action, "inference_ms": 13,
                      "room_contact": {"channel": int(part), "before": identity == "B", "goal": identity == "A"}}


def test_alias_collision_and_limit_never_reduce_room_by_slicing(review):
    snap = fixture()
    snap["devices"][0]["display_name"] = "B"
    def fail(*args):
        pytest.fail("ambiguous or oversized catalogue")
    assert review("raw", snap, fail, fail)["action"] == "clarify"
    snap["devices"] = [dict(snap["devices"][0], label=f"P{i}", display_name=f"Alias{i}") for i in range(8)]
    assert review("raw", snap, fail, fail)["action"] == "clarify"


@pytest.mark.parametrize("response", [
    ["A", "1", False, True, "contact"], ["A", "1", True, False, "contact"],
    ["A", "1", True, True, "other"],
    ["A", "1", 1, True, "contact"], ["A", "1", True, 1, "contact"],
])
def test_other_component_or_multiple_goals_prevent_direction_vote(review, response):
    result = review("opaque", fixture(), lambda *_: (response, 3),
                    lambda *_: pytest.fail("unexpected direction"))
    assert result["action"] == "clarify"
    assert "target" not in result


def test_conflicting_channel_number_cannot_be_reinterpreted(review):
    assert review("A 第2路", fixture(), lambda *_: (["A", "1", True, True, "contact"], 9),
                  lambda *_: pytest.fail("conflicting explicit number"))["action"] == "clarify"


@pytest.mark.parametrize("single", [True, False])
def test_contact_resolution_uses_existing_purpose_over_employee_room(review, single):
    import home_room_request_purpose as p

    original = "  arbitrary raw input  "
    intents = iter(["operate", "channel_write"])
    def purpose(state, question, options):
        assert original in state.values()
        return next(intents), 4
    def contact(specs, role):
        assert role == "default"
        return ["A", "1", single, True, "contact"], 3
    def choose(state, question, options):
        assert single and state["user_request"] == original
        return "close_contact", 5
    answer = p.select_purpose_action(original, fixture(), [], None, choose, choose_purpose=purpose,
                                     ground_panel=True, model_kelvin=True, contact_votes=contact)
    if single:
        assert answer == {"action": "close_contact", "target": "A", "inference_ms": 16,
                          "room_contact": {"channel": 1, "before": False, "goal": True}}
    else:
        assert answer == {"action": "clarify", "target": None, "inference_ms": 11}


@pytest.mark.parametrize("part", ["1", "backlight", "unspecified"])
def test_indicator_requires_independent_component_agreement(review, part):
    from home_contact_review import contact_in_room
    snap = fixture()
    snap["devices"][0]["state"]["backlight_on"] = True
    def batch(specs, role):
        return ["A", "1", True, True, "indicator"], 4

    def choose(state, question, choices):
        assert state.get("员工原话") == "opaque"
        if "unspecified" in choices:
            return part, 2
        if "multiple" in choices:
            return "1", 3
        return ("off" if part == "backlight" else "on"), 5
    result = contact_in_room("opaque", snap, batch, choose)
    assert "room_contact" not in result
    if part == "backlight":
        assert result == {"action": "backlight_off", "target": "A", "inference_ms": 11,
                          "room_backlight": {"before": True, "goal": False}}
    else:
        assert result["action"] == "clarify"


@pytest.mark.parametrize("legacy", [
    {"target": "clarify", "action": "clarify"},
    {"target": "A", "action": "close_contact", "room_contact": {"channel": 1, "before": False, "goal": True}},
])
def test_non_contact_cannot_reenter_legacy_single_contact_retry(review, monkeypatch, legacy):
    import home_room_request_purpose as p

    monkeypatch.setattr(p, "select_room_action", lambda *a, **k: {**legacy, "inference_ms": 70})
    replies = iter(["operate", "unsupported"])
    result = p.select_purpose_action("two tasks", fixture(), [], None, None,
                                     choose_purpose=lambda *_: (next(replies), 15),
                                     ground_panel=True, model_kelvin=True, contact_votes=lambda *_: pytest.fail())
    assert result == {"target": None, "action": "clarify", "inference_ms": 100}
