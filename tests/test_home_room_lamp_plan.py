from pathlib import Path

import pytest


@pytest.fixture
def score_lamp_plan(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from home_room_lamp_plan import score_lamp_plan as score
    return score

TEXT = "把台灯打开并设成3500K，走廊灯关掉"
ON = (True, 3500, None)
OFF = (False, None, None)
UNCHANGED = (None, None, None)


def room():
    return {
        "devices": [
            {"label": name, "online": True, "product_type": 3, "state": {}}
            for name in ("台灯", "走廊灯")
        ],
        "brightness_request": {"step_pp": 10, "amounts": []},
        "lamp_kelvin_choices": {"台灯": [3500], "走廊灯": []},
    }


class Voter:
    def __init__(self, forward, reverse=None):
        self.forward = forward
        self.reverse = forward if reverse is None else reverse

    def option_votes(self, rows, mode):
        assert mode == "default"
        n = len(rows) // 2
        for (context, question, options), (other, other_q, reversed_options) in zip(rows[:n], rows[n:], strict=True):
            assert context["员工原话"] == TEXT and context == other and question == other_q
            assert list(options) == list(reversed(reversed_options))
        assert ON in rows[1][2] and ON not in rows[2][2]
        return self.forward + self.reverse, 15


def test_allocate_two_named_lamps(score_lamp_plan):
    goals, ms = score_lamp_plan(Voter(["lamps", ON, OFF]), TEXT, room())
    assert goals == {"台灯": {"power": True, "color_temperature_kelvin": 3500}, "走廊灯": {"power": False}}
    assert ms == 15


@pytest.mark.parametrize("reverse", [
    ["other", ON, OFF], ["passive", ON, OFF], ["lamps", ON, UNCHANGED],
])
def test_disagreement_discards_entire_plan(score_lamp_plan, reverse):
    assert score_lamp_plan(Voter(["lamps", ON, OFF], reverse), TEXT, room()) == (None, 15)


def test_offline_member_discards_entire_plan(score_lamp_plan):
    context = room()
    context["devices"][1]["online"] = False
    assert score_lamp_plan(Voter(["lamps", ON, OFF]), TEXT, context) == (None, 15)


@pytest.mark.parametrize("text", ["打开台灯", "从3500K改成4500K", "改成3500.5K"])
def test_unsupported_quantity_skips_scoring(score_lamp_plan, text):
    assert score_lamp_plan(None, text, room()) == (None, 0)


def test_duplicate_lamp_names_skip_scoring(score_lamp_plan):
    context = room()
    context["devices"][1]["display_name"] = "台灯"
    assert score_lamp_plan(None, TEXT, context) == (None, 0)


def test_incomplete_score_response_raises(score_lamp_plan):
    with pytest.raises(ValueError, match="Incomplete room votes"):
        score_lamp_plan(Voter(["lamps"]), TEXT, room())
