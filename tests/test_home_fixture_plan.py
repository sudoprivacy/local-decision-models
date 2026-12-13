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


def test_aggregate_requires_full_results_and_separates_partial_actions_from_holds():
    from report_fixture_plans import evaluate
    base = dict(text="把灯打开并移动窗帘", powers={"a":"on"}, curtain="窗帘", position="half", coverage="now")
    cases = [dict(base, id="a"), dict(base, id="b"), dict(base, id="c", text="讲解下操作", coverage="defer")]
    rows = [dict(id="a", plan={"a":"on"}, ms=5), dict(id="b", plan={"a":"on","窗帘":"half"}, ms=7),
            dict(id="c", plan={}, ms=9)]
    assert evaluate(cases, rows) == dict(operation_requests=2, operation_incomplete=1, operation_exact=1,
        control_requests=1, control_nonempty=0, distinct_requests=2, distinct_exact_in_all_presentations=1, median_ms=7)
    for bad in (rows[:2], rows + [rows[1]]):
        with pytest.raises(ValueError):
            evaluate(cases, bad)
