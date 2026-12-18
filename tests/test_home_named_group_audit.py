from collections import Counter

from home_family_review_cases import normalized
from home_named_group_audit import OFFICE, cases, member_orders, shadow
from home_named_lamp_power import bind_one, split


def test_pairs_are_disjoint_from_named_fit_and_include_both_directions():
    data = list(cases())
    assert len(data) == 352
    assert not {normalized(z[-1]) for z in data} & {normalized(z[-1]) for z in split()[0]}
    assert all(bind_one(z[-1], z[1]) is not None for z in data)
    counts = Counter((room, direction, label) for room, _, _, label, direction, _ in data)
    assert set(counts[r, d, k] for r in ("office", "other")
               for d in ("on", "off") for k in ("rest", "room")) == {16}


def test_reverse_roster_keeps_raw_and_rejects_one_sided_expansion():
    raw = "先别动灯带1，其他灯全部打开"
    class Mock:
        def option_votes(self, specs, role):
            assert role == "member" and len(specs) == 4
            assert all(s[0]["员工原话"] == raw for s in specs)
            assert specs[0][0]["已登记灯具"] == specs[2][0]["已登记灯具"][::-1]
            return iter(("except", ("灯带1",), "except", ("灯带1",))), 1

    choices, cost = member_orders(Mock(), raw, OFFICE, "筒灯")
    assert cost == 1 and shadow(raw, OFFICE, "rest/on", choices) == "rest/on"
    assert shadow(raw, OFFICE, "room/on", choices) is None
    assert shadow(raw, OFFICE, "rest/on", [choices[0], ("all", ())]) is None
    assert shadow(raw, OFFICE, None, choices) is None
    assert shadow(raw, OFFICE, "rest/off", [("except", ("灯带2",))] * 2) is None
    assert shadow("灯带1和灯带2保持，其他灯关了", OFFICE, "rest/off", choices) is None
