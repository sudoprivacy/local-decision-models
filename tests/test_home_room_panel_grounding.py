import pytest

from home_room_request_purpose import select_purpose_action


@pytest.mark.parametrize(("votes", "current", "action", "binding"), [
    (["operate", "面板甲", "2", "2", "on"], False, "close_contact", {"channel": 2, "before": False, "goal": True}),
    (["operate", "面板甲", "1", "1", "off"], False, "open_contact", {"channel": 1, "before": True, "goal": False}),
    (["operate", "面板甲", "2", "2", "on"], True, "keep", None),
    (["operate", "面板甲", "2", "2"], None, "clarify", None),
    (["operate", "面板甲", "2", "multiple"], False, "clarify", None),
    (["operate", "面板甲", "2", "outside"], False, "clarify", None),
    (["operate", "面板甲", "unspecified"], False, "clarify", None),
    (["operate", "面板甲", "overview"], False, "clarify", None),
    (["operate", "面板甲", "backlight", "off"], False, "backlight_off", None),
    (["read", "面板甲", "面板甲", "2"], False, "read", None),
    (["hold"], False, "hold", None),
    (["help", "contact"], False, "help_request", None),
])
def test_grounded_contact_preserves_original_message(votes, current, action, binding):
    text = "  照我刚说的处理，先看清部件。  "
    room = {"observed_at": "2026-12-10T00:00:00Z", "devices": [
        {"label": "面板甲", "product_type": 13, "online": True,
         "state": {"channel_power": {"1": True, "2": current}, "backlight_on": True}}]}
    steps = iter(votes)

    def choose(state, question, options):
        assert text in state.values()
        vote = next(steps)
        assert vote in options
        return vote, 3

    result = select_purpose_action(text, room, [], None, choose, ground_panel=True)
    assert result["action"] == action and result.get("room_contact") == binding
    assert result.get("room_backlight") == ({"before": True, "goal": False} if action == "backlight_off" else None)
    assert result["inference_ms"] == len(votes) * 3


def test_room_group_scope_is_independent_of_panel_controls():
    from home_room_selection import group_scope_question, select_room_action

    text = "把屋里的照明一起关掉。"
    room = {"observed_at": "2026-01-01T00:00:00Z", "devices": [
        {"label": "左灯", "product_type": 3, "online": True, "state": {"power": True}},
        {"label": "右灯", "product_type": 3, "online": True, "state": {"power": False}},
        {"label": "面板", "product_type": 13, "online": True,
         "state": {"channel_power": {"1": True}, "backlight_on": True}},
    ]}
    for purpose in (None, "operate"):
        calls = []
        votes = iter([True, "lamp", "全部灯具", "exact", "turn_off"])

        def choose(state, question, options):
            assert text in state.values()
            calls.append((state, question, options))
            vote = next(votes)
            assert vote in options
            return vote, 1

        result = select_room_action(text, room, choose, include_groups=True, panel_purpose=purpose)
        assert calls[0] == group_scope_question(text, False)
        assert result == {"target": "group", "action": "turn_off", "group": "全部灯具",
                          "members": ["左灯", "右灯"], "inference_ms": 5}
