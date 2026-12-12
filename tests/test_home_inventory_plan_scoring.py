"""Verify whole-request scoring and abstention without loading model weights."""

from types import SimpleNamespace

import pytest

from home_decision_provider import Scorer


@pytest.mark.parametrize("purpose,opposite_coverage,expect_plan", [
    ("operate", "supported", True), ("operate", "missing", False), ("help", "supported", False),
])
def test_room_inventory_role_and_complete_coverage(purpose, opposite_coverage, expect_plan):
    scorer = Scorer.__new__(Scorer)
    scorer.args = SimpleNamespace(plan_adapter="fixture")
    text = "  让灯亮起来，帘子也关严实。  "
    snapshot = {"observed_at": "sample", "devices": [
        {"label": "one", "display_name": "台灯", "product_type": 3},
        {"label": "motor", "product_type": 6},
    ]}
    calls = []

    def votes(specs, role):
        calls.append(role)
        if role == "purpose":
            answers = [purpose]
        else:
            assert all(question[0]["员工原话"] == text for question in specs)
            answers = [("one",), (True, 0), ("one",), (True, 0), 0, 0, "supported", opposite_coverage]
        assert all(choice in options for choice, (_, _, options) in zip(answers, specs, strict=True))
        return iter(answers), 3

    scorer.option_votes = votes
    result = scorer.inventory_plan(text, snapshot)
    assert calls == (["purpose", "plan"] if purpose == "operate" else ["purpose"])
    assert result["executed"] is False and result["observed_at"] == "sample"
    assert result["steps"] == ([{"targets": "room_lamps", "labels": ["one"], "goal": True},
                                {"targets": "room_curtains", "labels": ["motor"], "goal": 0}] if expect_plan else [])
