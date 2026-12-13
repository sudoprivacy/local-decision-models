import pytest

from home_lamp_block_plan import lamp_block_plan, lamp_block_questions
from home_room_request_purpose import select_purpose_action


def room(count):
    return {"observed_at": "2026-12-13T01:30:00+00:00", "devices": [
        {"label": f"L{i}", "display_name": f"走廊灯{i}", "product_type": 3,
         "online": True, "state": {"power": False}}
        for i in range(count)
    ]}


@pytest.mark.parametrize("count", range(2, 14))
def test_questions_cover_the_inventory_without_combining_employees_or_truncating_options(count):
    observed = room(count)
    original = "  让几盏亮起来，其余照旧。  "
    specs = lamp_block_questions(original, observed)
    assert all(state["员工原话"] == original and len(options) <= 16 for state, _, options in specs)
    names = [name for state, _, _ in specs[2:] for name in state["本栏灯具"]]
    assert names == [device["display_name"] for device in observed["devices"]]
    for state, _, options in specs[2:]:
        assert len(options) == 2 ** len(state["本栏灯具"]) + 1


def test_noncontiguous_labels_use_the_registered_subset_with_model_selected_direction():
    observed = room(5)
    def score(specs):
        answers = ["turn_off", "turn_off", ("L0",), ("L3", "L4")]
        assert all(key in options for key, (_, _, options) in zip(answers, specs, strict=True))
        return iter(answers), 12
    plan, elapsed = lamp_block_plan("请关一下指定的几盏灯", observed, score)
    assert (elapsed, plan["action"], plan["members"]) == (12, "turn_off", ["L0", "L3", "L4"])
    assert plan["group"].startswith("选定灯具/")


@pytest.mark.parametrize("answers", [
    ["turn_off", "turn_on"],
    ["turn_on", "turn_on", ("L1",), ()],
    ["turn_on", "turn_on", "unknown"],
])
def test_conflicting_or_incomplete_multi_lamp_decision_prescribes_no_action(answers):
    plan, elapsed = lamp_block_plan("核对这一组灯", room(4), lambda _: (iter(answers), 12))
    assert plan == {"target": "clarify", "action": "clarify", "inference_ms": elapsed}


def test_other_intents_reuse_original_room_selection_and_account_for_both_passes():
    original = "  请把关灯这句话翻译成法语。  "
    def group_first(raw, snapshot):
        return lamp_block_plan(raw, snapshot, lambda _: (iter(["other"]), 11))
    def ordinary(state, question, options):
        assert state["员工原话"] == original and "text" in options
        return "text", 6
    result = select_purpose_action(original, room(4), [], None, ordinary, group_first=group_first)
    assert result == {"target": None, "action": "text_request", "inference_ms": 17}


@pytest.mark.parametrize("adapter,expected", [(None, "default"), ("test-adapter", "block")])
def test_provider_selects_the_block_readout_only_for_its_questions(adapter, expected):
    from types import SimpleNamespace
    from home_decision_provider import Scorer

    snapshot = dict(room(4), completed_power_changes=[], latest_change=None)
    raw = "  两盏走廊灯现在打开，其他照旧。  "
    scorer = object.__new__(Scorer)
    scorer.args = SimpleNamespace(score_request_purpose=True, lamp_block_plan=True, lamp_block_adapter=adapter)
    def vote(specs, role):
        assert role == expected and all(spec[0]["员工原话"] == raw for spec in specs)
        return iter(["turn_on", "turn_on", ("L0", "L1"), ()]), 9
    scorer.option_votes = vote
    answer = scorer.observed_room(raw, snapshot)
    assert answer["members"] == ["L0", "L1"] and answer["action"] == "turn_on"
    assert answer["inference_ms"] == 9 and answer["executed"] is False
