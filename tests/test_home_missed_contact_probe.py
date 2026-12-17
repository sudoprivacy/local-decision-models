from copy import deepcopy

import pytest
from home_missed_contact_probe import confirm_channel, review_missed_channel

ROOM = {"devices": [
    {"label": "A", "product_type": 7, "online": True, "state": {"channel_power": {"1": False, "2": True}}},
    {"label": "B", "product_type": 13, "online": True, "state": {"channel_power": {"1": False}}},
]}
PROPOSAL = {"target": "A", "action": "close_contact", "room_contact": {"channel": 1, "before": False, "goal": True}}


def test_channel_class_identity_and_current_state_are_independent_checks():
    assert confirm_channel(ROOM, "relay", PROPOSAL)
    assert not confirm_channel(ROOM, "panel", PROPOSAL)
    assert confirm_channel(ROOM, "panel", {**PROPOSAL, "target": "B"})
    assert not confirm_channel(ROOM, "relay", {**PROPOSAL, "target": "B"})
    assert not confirm_channel(ROOM, "relay", {**PROPOSAL, "action": "open_contact"})
    assert not confirm_channel(ROOM, "relay", {**PROPOSAL, "action": "keep"})
    assert not confirm_channel({"devices": ROOM["devices"] * 2}, "relay", PROPOSAL)
    offline = deepcopy(ROOM)
    offline["devices"][0]["online"] = False
    assert not confirm_channel(offline, "relay", PROPOSAL)
    assert review_missed_channel("测试", ROOM, "lamp", None) == (None, 0)


@pytest.mark.parametrize("change", [{"channel": True}, {"channel": 0}, {"channel": 2},
                                    {"channel": 3}, {"before": 0}, {"before": True}, {"goal": None}])
def test_no_mismatched_or_skipped_contact_observation(change):
    assert not confirm_channel(ROOM, "relay", {**PROPOSAL, "room_contact": {**PROPOSAL["room_contact"], **change}})
