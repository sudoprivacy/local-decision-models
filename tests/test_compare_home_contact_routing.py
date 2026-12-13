import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_home_contact_routing import combined, outcome


def test_new_intent_only_admits_an_existing_address_on_an_unresolved_room_decision():
    base = {"action": "read"}
    expected = dict(label="synthetic", channel=2, before=True, goal=False)
    action = dict(
        action="open_contact", target="synthetic", room_contact={"channel": 2, "before": True, "goal": False}
    )
    assert outcome(combined(base, action, False), expected) == "missed_change"
    assert outcome(combined(base, action, True), expected) == "correct_write"
    assert outcome(combined(base, action, True), None) == "unrequested_write"
    assert outcome({"action": "open_contact", "target": "group"}, None) == "no_single_write"
    assert outcome({**action, "channel": 1}, expected) == "wrong_write"
    assert (
        outcome({**action, "room_contact": {**action["room_contact"], "before": False}}, expected) == "wrong_write"
    )
    for name in ("hold", "future_rule", "help_request", "close_contact", "text_request"):
        assert combined({"action": name}, action, True) == {"action": name}
    keep = dict(action="keep", target="synthetic", channel=2)
    assert combined(keep, action, True) == keep
    assert outcome(keep, {**expected, "before": False}) == "correct_keep"
