import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from home_decision_provider import Scorer, TiedDecision
from home_fixture_plan import fixture_groups, fixture_questions


def test_name_groups_keep_unique_physical_members_and_bound_choices():
    names = ["条灯2", "壁灯", "条灯1", "条灯3", "A_1", "A-2"]
    groups = fixture_groups(names)
    assert groups == [("条灯", ("条灯2", "条灯1")), ("条灯", ("条灯3",)), ("壁灯", ("壁灯",)), ("A", ("A_1", "A-2"))]
    text = "写份说明讲讲灯和帘子怎么动。"
    specs = fixture_questions(text, names, "帘")
    assert [len(options) for _, _, options in specs] == [9, 3, 3, 9, 5, 3]
    assert all(state["员工原话"] == text and state["灯具"] == names for state, _, _ in specs)
    with pytest.raises(ValueError):
        fixture_groups(["条灯1", "条灯1"])


@pytest.mark.parametrize("mode", ["mixed", "disagreement", "unsupported", "tie"])
def test_inventory_endpoint_returns_whole_agreed_employee_plan(mode):
    raw = "第一盏亮、第二盏灭；把帘子送到中间。"
    room = {"devices": [
        {"label":"a", "product_type":3, "display_name":"格灯1"},
        {"label":"b", "product_type":3, "display_name":"格灯2"},
        {"label":"c", "product_type":6, "display_name":"帘子"},
    ], "observed_at":"2026-12-01T12:00:00Z"}
    def score(specs, role):
        assert role == "plan" and len(specs) == 6
        for a, b in zip(specs[:3], specs[3:], strict=True):
            assert a[:2] == b[:2] and a[0]["员工原话"] == raw
            assert list(a[2]) == list(reversed(b[2]))
        def answers():
            for i in range(2):
                yield ("on", "off")
                if mode == "tie" and i:
                    raise TiedDecision(0)
                yield "keep" if i and mode == "disagreement" else "half"
                yield "unsupported" if mode == "unsupported" else "now"
        return answers(), 411
    scorer = SimpleNamespace(args=SimpleNamespace(fixture_plans=True, plan_adapter="fixture"), option_votes=score)
    reply = Scorer.inventory_plan(scorer, raw, room)
    assert reply["mode"] == "advice" and reply["executed"] is False and reply["inference_ms"] == 411
    assert reply["observed_at"] == room["observed_at"]
    if mode == "mixed":
        assert reply["steps"] == [
            {"targets":"room_lamps", "labels":["b"], "goal":False},
            {"targets":"room_lamps", "labels":["a"], "goal":True},
            {"targets":"room_curtains", "labels":["c"], "goal":50},
        ]
    else:
        assert reply["action"] == "clarify" and reply["steps"] == []
