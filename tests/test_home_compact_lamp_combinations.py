"""Compare presentation variants of a lamp scope request without dispatch."""

import itertools

from home_lamp_relation import reference_options
from home_room_selection import lamp_relation_vote


def test_combinations_keep_both_questions_order_and_selection():
    raw = "  除了演示用灯和壁灯2，其余的都关掉。  "
    for names in itertools.permutations(("壁灯1", "壁灯2", "柜灯", "顶灯")):
        ballots = []

        def batch(specs):
            ballots.append(specs)
            return iter(["except", tuple(sorted(("柜灯", "壁灯2")))]), 7

        def direction(state, question, options):
            assert state == {"员工原话": raw}
            return "turn_off", 3

        for compact in (False, True):
            result = lamp_relation_vote(raw, names, batch, direction, demo_name="柜灯",
                                        compact_combinations=compact)
            assert result == (["preserve" if n in ("柜灯", "壁灯2") else "turn_off" for n in names], 10)
        old, new = ballots
        assert new[0] == old[0] and new[1][:2] == old[1][:2]
        assert new[0][0]["员工原话"] == raw
        refs, packed = old[1][2], new[1][2]
        assert list(refs) == list(packed)
        assert packed[("柜灯",)] == refs[("柜灯",)] == "柜灯（办公室演示灯）"
        assert packed[("壁灯1", "壁灯2")] == refs[("壁灯1", "壁灯2")]
        assert sum(refs[k] != packed[k] for k in refs) == 3
        assert all("办公室演示灯" not in value for group, value in packed.items() if len(group) > 1)


def test_ambiguous_combination_uses_original_labels_and_oversized_rooms_still_fall_back():
    names = ["A", "B", "A、B"]
    display = {"A": "A（办公室演示灯）", "B": "B", "A、B": "A、B"}
    assert reference_options(names, display=display, compact_combinations=True) == reference_options(
        names, display=display)
    assert reference_options(["X", "X"], compact_combinations=True) is None
    assert reference_options(list("abcdef"), compact_combinations=True) is None
    assert reference_options(names, compact_combinations=True) == reference_options(names)


def test_family_members_keep_all_identifiers_and_demo_role_on_the_roster():
    names = ["壁灯1", "壁灯2", "壁灯3", "落地灯"]
    display = {name: name for name in names}
    display["壁灯2"] += "（办公室演示灯）"
    old = reference_options(names, display=display)
    packed = reference_options(names, display=display, compact_combinations=True)
    assert list(old) == list(packed)
    assert packed[("壁灯2",)] == display["壁灯2"]
    assert packed[tuple(names[:3])] == "壁灯这一类（壁灯1、壁灯2、壁灯3）"


def test_roster_in_choices_requires_exact_role_order_and_membership():
    from home_lamp_relation import relation_questions

    raw = "只留演示灯开着"
    names = ["灯1", "灯2", "灯3"]
    display = {name: name for name in names}
    display["灯1"] += "（办公室演示灯）"
    choices = reference_options(names, display=display, compact_combinations=True)
    labels = list(display.values())
    first, second = relation_questions(raw, labels, choices)
    a, b = relation_questions(raw, labels, choices, roster_in_choices=True)
    assert a == first and b[1:] == second[1:]
    assert b[0] == {"员工原话": raw}
    for roster in (labels[::-1], names, labels[:-1], labels + ["灯4"]):
        assert relation_questions(raw, roster, choices, roster_in_choices=True) == relation_questions(
            raw, roster, choices)


def test_general_selector_accepts_original_mounted_protocol(monkeypatch):
    import home_lamp_relation as relation

    original_options = relation.reference_options
    original_questions = relation.relation_questions
    # Installed images without the optional overlay accept only these parameters.
    monkeypatch.setattr(relation, "reference_options",
                        lambda names, *, display: original_options(names, display=display))
    monkeypatch.setattr(relation, "relation_questions",
                        lambda raw, roster, refs: original_questions(raw, roster, refs))

    def batch(specs):
        assert specs[0][0] == specs[1][0]
        assert "办公室演示灯" in specs[1][2][("A", "B")]
        return iter(["only", ("A", "B")]), 2

    roles, cost = lamp_relation_vote("开A和B", ["A", "B", "C"], batch, lambda *_: ("turn_on", 1), demo_name="A")
    assert roles == ["turn_on", "turn_on", "preserve"] and cost == 3
