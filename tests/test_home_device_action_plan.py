from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from home_device_action_plan import decide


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
