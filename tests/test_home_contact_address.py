import pytest


@pytest.fixture
def decide(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from home_contact_address import score_contact_address
    return score_contact_address


def panel(online=True, state=False):
    return {"label": "panel", "display_name": "近门面板", "product_type": 13, "online": online,
            "state": {"channel_power": {"1": True, "2": state}}}


class Votes:
    def __init__(self, forward, reverse=None):
        self.forward = forward
        self.reverse = forward if reverse is None else reverse

    def option_votes(self, questions, role):
        assert role == "default"
        for first, second in zip(questions[:4], questions[4:], strict=True):
            assert first[0] == second[0] == {"员工原话": " 近门面板，第二路接通。 "}
            assert list(first[2]) == list(reversed(second[2]))
        return self.forward + self.reverse, 21


RAW = " 近门面板，第二路接通。 "
YES = [("panel", 2), "panel", 2, "close"]


def test_distinct_target_and_direction_must_agree(decide):
    p, ms = decide(Votes(YES), RAW, {"devices": [panel()]})
    assert (p, ms) == ({"target": "panel", "channel": 2, "action": "close_contact",
                        "room_contact": {"channel": 2, "before": False, "goal": True}}, 21)


def test_already_at_goal_identifies_the_unchanged_channel(decide):
    p, _ = decide(Votes(YES), RAW, {"devices": [panel(state=True)]})
    assert p == {"target": "panel", "channel": 2, "action": "keep"}


@pytest.mark.parametrize("forward,reverse", [
    (YES, [("panel", 2), "panel", 1, "close"]),
    ([("panel", 2), "panel", 1, "close"], None),
    ([None, "panel", 2, "close"], None), ([("panel", 2), "panel", 2, None], None),
])
def test_no_action_on_conflicting_or_missing_selection(decide, forward, reverse):
    assert decide(Votes(forward, reverse), RAW, {"devices": [panel()]}) == (None, 21)


@pytest.mark.parametrize("row", [panel(online=False), panel(state=None)])
def test_unavailable_contact_abstains(decide, row):
    assert decide(Votes(YES), RAW, {"devices": [row]}) == (None, 21)


def test_empty_inventory_and_incomplete_response(decide):
    assert decide(None, RAW, {"devices": []}) == (None, 0)
    with pytest.raises(ValueError, match="Incomplete"):
        decide(Votes([]), RAW, {"devices": [panel()]})
