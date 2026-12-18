from collections import Counter
from itertools import combinations

import pytest
from home_lamp_enumeration_audit import OFFICE, OTHER, cases, compare, questions


@pytest.mark.parametrize("names", (OFFICE, OTHER, ("灯1", "灯2", "灯3", "另一盏")))
def test_choices_cover_proper_subsets_without_changing_existing_labels(names):
    for order in (names, names[::-1]):
        relation, old, new, inverse = questions("原话", order, names[2])
        assert all(q[0]["员工原话"] == "原话" for q in (relation, old, new, inverse))
        assert old[:2] == new[:2]
        assert all(new[2][k] == v for k, v in old[2].items())
        assert len(new[2]) == 15 and list(new[2])[-1] == ()
        assert set(new[2]) == {tuple(sorted(g)) for r in range(4) for g in combinations(order, r)}
        assert set(inverse[2]) == {k for k in new[2] if len(k) in (0, 3)}


def test_cases_and_roster_order():
    samples = list(cases())
    assert len(samples) == 128
    assert Counter(t for _, t, _, _ in samples) == {
        "list1": 16, "list2": 24, "list3": 16, "spoken": 16,
        "except": 16, "all": 4, "family": 4, "cancel": 16, "question": 16,
    }
    assert len({(roster, raw) for roster, _, raw, _ in samples}) == len(samples)
    for names, role, _, members in samples:
        assert (not members) == (role in ("question", "cancel"))
        assert set(members) <= set(names)


def test_votes_are_compared_without_filling_a_missing_vote():
    class Example:
        def option_votes(self, specs, role):
            assert role == "member"
            seq = specs[0][0]["已登记灯具"]
            return iter(("only", tuple(seq[:2]), tuple(seq[:3]), ())), 0

    forward, reverse = compare(Example(), "开三盏", OFFICE)
    assert forward == (set(OFFICE[:2]), set(OFFICE[:3]), set(), set(OFFICE[:3]))
    assert reverse == (set(OFFICE[-2:]), set(OFFICE[-3:]), set(), set(OFFICE[-3:]))
    with pytest.raises(ValueError):
        questions("无效清单", OFFICE[:3])
