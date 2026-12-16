import pytest
from types import SimpleNamespace

from home_decision_provider import Scorer
from home_lamp_scope_forecast import forecast
from home_partition_vote import NAMED, ROLE, ballot_role
from home_room_selection import group_scope_question, group_device_class_question
from lamp_reference_partitions import paired_questions

NAMES = ["门边光1", "壁光", "门边光2", "落地灯"]


@pytest.mark.parametrize("primary,count,kind,expected", [
    (False, "other", "lamp", "ordinary"),
    (False, "group", "relay", "ordinary"),
    (False, "group", "panel", "ordinary"),
    (False, "group", "lamp", "corroborate"),
    (True, "other", "lamp", "primary"),
    (True, "group", "panel", "primary"),
])
def test_scope_request_preserves_text_and_can_only_reconsider_lamps(primary, count, kind, expected):
    raw = "  麻烦你  帮我处理下  "
    def model(inputs, role):
        assert role == "default"
        assert all(raw in state.values() for state, _, _ in inputs)
        assert inputs[1][0]["登记照明"] == NAMES
        return iter((primary, count, kind)), 63
    route, selected, cost = forecast(model, raw, NAMES, group_scope_question(raw, False),
                                     group_device_class_question(raw))
    assert route == expected and cost == 63
    assert selected == (None if expected == "ordinary" else kind)


def test_uses_number_of_distinct_sets_not_verb_or_position():
    for text in ("开壁光和落地灯", "壁光和落地灯都别动"):
        q = paired_questions(text, NAMES)
        assert ballot_role(q, True, True) == NAMED
        assert ballot_role(q, True, False) == ROLE
    assert ballot_role(paired_questions("开门边光", NAMES), True, True) == ROLE


@pytest.mark.parametrize("primary,relation,review,outcome", [
    (True, None, "exact", "turn_on"),
    (True, None, "different", "clarify"),
    (False, "all", "exact", "turn_on"),
    (False, "all", "different", "clarify"),
    (False, "none", None, "clarify"),
])
def test_second_scope_needs_independent_membership_and_final_review(primary, relation, review, outcome):
    scorer = Scorer.__new__(Scorer)
    scorer.args = SimpleNamespace(score_request_purpose=True, purpose_adapter="purpose", relation_members=True,
                                  ground_room_panel=True, member_adapter="members", batch_group_direction=True,
                                  forecast_lamp_scope=True, defer_lamp_reference=True)
    room = dict(observed_at="2026-11-01T13:00:00Z", completed_power_changes=[], latest_change=None,
                devices=[dict(label=f"色温灯{i}", display_name=n, product_type=3, online=True, state={"power": False})
                         for i, n in enumerate(NAMES, 1)])
    calls = []
    def option_votes(q, role):
        calls.append(role)
        if role == "member":
            assert not primary and len(q) == 1
            return iter([relation]), 7
        assert len(q) == 3 and role == "default"
        return iter([primary, "group", "lamp"]), 15

    def choose(state, spec, actions, **kwargs):
        answer = "operate" if "operate" in actions else review if "exact" in actions else "turn_on"
        calls.append(answer)
        assert answer in actions
        return answer, 2

    scorer.option_votes = option_votes
    scorer.choose = choose
    scorer.partition_infer = lambda q: [[{"probs": [1, 0, 0, 0]}, {"probs": [0, 1, 0]}]] * 2
    answer = scorer.observed_room("屋里所有灯帮忙打开", room)
    assert answer["executed"] is False and answer["action"] == outcome
    assert ("member" in calls) is not primary
    assert (calls[-1] == review) is (review is not None)
    assert ("members" in answer) is (outcome == "turn_on")
