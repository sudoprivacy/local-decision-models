import pytest

from home_lamp_pair_roles import questions, resolve
from home_room_selection import lamp_relation_vote


@pytest.mark.parametrize("size", [1, 2, 3, 4, 5, 6, 13])
def test_both_independently_selected_roles_cover_every_lamp(size):
    names = [f"灯{i}" for i in range(size)]
    raw = "  保持原话\n。"
    specs = questions(raw, names, {n: n for n in names})
    for pattern in (names[:1], names[::2], names[1::2], names):
        operated = set(pattern)
        votes = []
        for i, (state, _, choices) in enumerate(specs):
            assert state["员工原话"] == raw
            assert len(choices) <= 5
            group = names[(i//2)*2:(i//2)*2+2]
            expected = operated if i % 2 == 0 else set(names) - operated
            answer = tuple(n for n in group if n in expected)
            assert answer in choices
            votes.append(answer)
        assert resolve(names, iter(votes)) == (operated or None)


def test_disagreement_or_ambiguous_role_never_becomes_a_group():
    names = ["甲", "乙", "丙"]
    for bad in [None, ("甲",), (), ("其他",)]:
        assert resolve(names, [("甲",), bad, ("丙",), ()]) is None
    assert resolve(names, [("甲",), ("乙",), (), ("丙",)]) == {"甲"}
    with pytest.raises(ValueError):
        resolve(names, [("甲",), ("乙",)])
    with pytest.raises(ValueError):
        questions("原话", ["甲","甲"], {"甲":"甲"})


def test_both_questions_run_together_before_a_single_direction_vote():
    calls = []
    names = ["条灯1", "条灯2", "筒灯", "射灯"]
    def batch(specs):
        calls.append("relation")
        assert len(specs) == 1
        return iter(["only"]), 3

    def pairs(specs):
        calls.append("roles")
        assert len(specs) == 4
        assert all(s["房间全部灯具"][2] == "筒灯（办公室演示灯）" for s, _, _ in specs)
        return iter([(), tuple(names[:2]), tuple(names[2:]), ()]), 5

    def direction(*spec):
        calls.append("direction")
        return "turn_off", 7

    result, elapsed = lamp_relation_vote("关筒灯和射灯", names, batch, direction,
                                         demo_name="筒灯", defer_reference=True, pair_batch=pairs)
    assert calls == ["relation","roles","direction"]
    assert result == ["preserve","preserve","turn_off","turn_off"] and elapsed == 15
