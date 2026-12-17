from copy import deepcopy

import pytest
from home_family_ballot_probe import corroborates, family_ballots


def lamps():
    return [{"label": str(i), "product_type": 3, "display_name": name}
            for i, name in enumerate(("柜灯1", "主灯", "柜灯2", "角灯"))]


def test_only_inventory_and_literal_request_are_given_to_ballots():
    rows = lamps()
    raw = "  任意的用户原话？  "
    original = deepcopy(rows)
    family, specs = family_ballots(raw, rows, ["2", "0"])
    assert rows == original and family == "柜灯"
    assert all(s["员工原话"] == raw for s, _, _ in specs)
    assert specs[1][0]["其他灯"] == ["主灯", "角灯"]
    assert specs[1][0]["该类的所有设备"] == ["柜灯1", "柜灯2"]
    assert "turn_on" in specs[3][2] and "turn_off" in specs[3][2]
    good = [family, "exact", "turn_on", "turn_on"]
    assert corroborates(family, "turn_on", iter(good))
    assert not corroborates(family, "turn_off", good)
    for index in range(4):
        wrong = good.copy()
        wrong[index] = None
        assert not corroborates(family, "turn_on", wrong)
    assert not corroborates(family, "turn_on", good[:-1])


@pytest.mark.parametrize("selected", [["0"], ["0", "0"], ["0", "1"], ["0", "5"], ["0", "1", "2", "3"]])
def test_no_partial_mixed_unknown_or_whole_family_candidate(selected):
    with pytest.raises(ValueError):
        family_ballots("测试", lamps(), selected)


def test_ambiguous_family_name_is_not_usable():
    rows = lamps()
    rows[0]["display_name"] = rows[2]["display_name"]
    with pytest.raises(ValueError):
        family_ballots("测试", rows, ["0", "2"])
