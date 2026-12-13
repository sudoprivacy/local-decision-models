from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from home_device_action_plan import decide, inventory_advice, questions, score_plan_pair


class Scorer:
    def __init__(self, votes):
        self.votes = votes
        self.calls = []

    def option_votes(self, specs, role):
        self.calls.append((specs, role))
        return iter(self.votes), 37


@pytest.mark.parametrize("position,coverage,expected", [
    ("open", "now", {"甲灯": "off", "丙灯": "on", "卷帘": "open"}),
    ("keep", "now", {"甲灯": "off", "丙灯": "on"}),
    ("other", "now", {}),
    ("open", "unsupported", {}),
    ("open", "defer", {}),
])
def test_complete_plan_keeps_individual_directions_and_requires_full_coverage(position, coverage, expected):
    text = "甲灯关掉，丙灯点亮，帘子打开。"
    scorer = Scorer(["off", "keep", "on", position, coverage])
    plan, detail = decide(scorer, text, ["甲灯", "乙灯", "丙灯"], "卷帘", reverse=True)
    assert plan == expected
    assert detail["elapsed_ms"] == 37
    (specs, role), = scorer.calls
    assert role == "default" and len(specs) == 5
    assert all(spec[0]["员工原话"] == text for spec in specs)
    assert list(specs[0][2]) == ["keep", "off", "on"]


@pytest.mark.parametrize("second_on", [True, False])
def test_inventory_advice_maps_both_orders_to_registered_devices(second_on):
    first = ["off", "on", "half", "now"]
    second = first if second_on else ["off", "keep", "half", "now"]

    class OrderedScorer(Scorer):
        def option_votes(self, specs, role):
            self.votes = second if self.calls else first
            return super().option_votes(specs, role)

    room = {"observed_at": "2026-12-01T00:00:00Z", "devices": [
        {"label": "a", "display_name": "甲灯", "product_type": 3},
        {"label": "b", "display_name": "乙灯", "product_type": 3},
        {"label": "c", "display_name": "卷帘", "product_type": 6},
    ]}
    scorer = OrderedScorer([])
    answer = inventory_advice(scorer, "关甲灯，开乙灯，卷帘到一半", room, "plan")
    expected = [{"targets": "room_lamps", "labels": ["a"], "goal": False},
                {"targets": "room_lamps", "labels": ["b"], "goal": True},
                {"targets": "room_curtains", "labels": ["c"], "goal": 50}]
    assert answer["steps"] == (expected if second_on else [])
    assert answer["action"] == ("propose_plan" if second_on else "clarify")
    assert answer["observed_at"] == room["observed_at"] and answer["executed"] is False
    assert answer["inference_ms"] == 74 and [role for _, role in scorer.calls] == ["plan", "plan"]


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_packed_votes_preserve_every_question_order_and_charge_once(n):
    text, curtain = "关指定灯，窗帘开一半", "卷帘"
    names = [f"壁灯{i}" for i in range(n)]
    scorer = Scorer(["off"] * n + ["keep"] * n + ["half", "now", "close", "now"])
    first, second, ms = score_plan_pair(scorer, text, names, curtain, "plan", pack_orders=True)
    assert first == {**dict.fromkeys(names, "off"), curtain: "half"}
    assert second == {curtain: "close"}
    assert ms == 37
    (specs, role), = scorer.calls
    direct = questions(text, names, curtain)
    reverse = questions(text, names, curtain, reverse=True)
    assert role == "plan"
    assert specs == direct[:n] + reverse[:n] + direct[n:] + reverse[n:]
