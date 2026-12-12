import pytest

from home_lamp_relation import review_group_partition


LIGHTS = {"a": "台灯", "b": "壁灯1", "c": "壁灯2", "d": "吊灯"}


def test_room_review_binds_the_opposite_pair_to_the_original_request():
    room = {"devices": [{"label": k, "display_name": v, "product_type": 3} for k, v in LIGHTS.items()]}
    first = {"target": "group", "action": "turn_on", "group": "other", "members": ["d", "a"], "inference_ms": 10}
    raw = "台灯和吊灯不要动，只开两盏壁灯。"

    def prefer_wall(questions):
        left, right = questions
        assert left[0] == right[0] == {"员工原话": raw}
        assert left[2]["second"] == right[2]["first"]
        return iter(["second", "first"]), 22

    assert review_group_partition(raw, room, first, prefer_wall) == {
        "target": "group", "action": "turn_on", "group": "全部壁灯", "members": ["b", "c"], "inference_ms": 32}
    disagree = lambda _: (["first", "first"], 11)
    assert review_group_partition(raw, room, first, disagree) == {
        "target": "clarify", "action": "clarify", "inference_ms": 21}


def test_no_extra_vote_for_reads_or_whole_room_power():
    room = {"devices": [{"label": k, "display_name": v, "product_type": 3} for k, v in LIGHTS.items()]}
    for plan in ({"target": "room", "action": "list_devices"},
                 {"target": "group", "action": "turn_off", "members": list(LIGHTS), "inference_ms": 10}):
        assert review_group_partition("员工原话", room, plan, lambda _: pytest.fail("unused")) is plan


@pytest.mark.parametrize("members", [list(LIGHTS), ["b", "c"]])
def test_partial_instruction_requires_complete_scope_in_both_orders(members):
    room = {"devices": [{"label": k, "display_name": v, "product_type": 3} for k, v in LIGHTS.items()]}
    plan = {"target": "group", "action": "turn_off", "members": members, "inference_ms": 8}
    raw = "关掉这些灯，顺便合上窗帘。"

    def votes(questions):
        left, right = questions[-2:]
        assert left[0]["员工原话"] == right[0]["员工原话"] == raw
        assert list(left[2]) == list(reversed(right[2]))
        member_votes = [] if len(members) == len(LIGHTS) else ["first", "second"]
        assert len(questions) == len(member_votes) + 2
        return member_votes + ["complete", "multiple"], 11

    assert review_group_partition(raw, room, plan, votes, check_scope=True) == {
        "target": "clarify", "action": "clarify", "inference_ms": 19}


def test_complete_scope_preserves_target_and_corrects_mirrored_subset():
    room = {"devices": [{"label": k, "display_name": v, "product_type": 3} for k, v in LIGHTS.items()]}
    plan = {"target": "group", "action": "turn_on", "members": ["a", "d"], "inference_ms": 8}
    raw = "只开两盏壁灯。"
    vote = lambda _: (["second", "first", "complete", "complete"], 13)
    result = review_group_partition(raw, room, plan, vote, check_scope=True)
    assert (result["members"], result["inference_ms"]) == (["b", "c"], 21)
    full = {**plan, "members": list(LIGHTS)}
    assert review_group_partition("打开全部灯具。", room, full, lambda _: (["complete"] * 2, 7),
                                  check_scope=True) == {**full, "inference_ms": 15}
