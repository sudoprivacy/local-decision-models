from itertools import combinations
import pytest

from compare_lamp_final_review import counterexamples, questions

ROOM = {"devices": [{"product_type": 3, "display_name": name, "label": f"L{i}"}
                    for i, name in enumerate(("条灯1", "日光灯", "条灯2", "壁灯"))]
                   + [{"product_type": 6, "display_name": "幕布", "label": "C"}]}


@pytest.mark.parametrize("size", (2, 3, 4))
@pytest.mark.parametrize("action", ("turn_on", "turn_off"))
def test_complete_plan_and_each_negative(size, action):
    roster = [r["label"] for r in ROOM["devices"][:4]]
    for subset in combinations(roster, size):
        variants = list(counterexamples(roster, subset, action))
        assert {v[0] for v in variants} == {
            2: {"exact", "reverse", "extra", "swap"},
            3: {"exact", "reverse", "extra", "swap", "omit"},
            4: {"exact", "reverse", "omit"},
        }[size]
        text = "  一起打开条灯，壁灯保持。 "
        for label, members, direction in variants:
            assert ((members == set(subset)) and (direction == action)) == (label == "exact")
            specs = questions(text, ROOM, members, direction)
            assert all(s["员工原话"] == text and "exact" in choices for s, _, choices in specs)
            table = specs[2][0]["房间每盏灯的拟执行动作"]
            assert set(table) == {d["display_name"] for d in ROOM["devices"][:4]}
            verb = "打开" if direction == "turn_on" else "关闭"
            assert {k for k, v in table.items() if v == verb} == {
                d["display_name"] for d in ROOM["devices"] if d["label"] in members
            }


@pytest.mark.parametrize("members", (["L1", "C"], ["L2", "L2"], ["L1"], ["x", "y"]))
def test_reject_invalid_room_plans(members):
    with pytest.raises(ValueError):
        questions("关闭灯光", ROOM, members, "turn_off")


def review_rows():
    for ix in range(282):
        if ix >= 142:
            examples = [("negative", None, "turn_off")]
        else:
            count = 4 if ix < 36 else 3 if ix < 78 else 2
            examples = list(counterexamples(range(4), range(count), "turn_on"))
        for case, _, direction in examples:
            yield dict(ix=ix, kind="sample", case=case, direction=direction,
                       verdicts=[True, False, case == "exact", case == "swap"])


def test_false_acceptance_is_not_mixed_with_correct_plan_recall():
    from compare_lamp_final_review import summary

    result = summary(dict(i=i, **row) for i, row in enumerate(review_rows()))
    assert result["exact"] == {"rows": 142, "accepted": [142, 0, 142, 0]}
    assert result["swap"] == {"rows": 106, "accepted": [106, 0, 0, 106]}
    assert result["negative"]["accepted"] == [140, 0, 0, 0]


@pytest.mark.parametrize("changes", ({"i": 3}, {"case": "exact"}, {"direction": "turn_on"}, {"ix": 999},
                                     {"verdicts": [0] * 4}, {"verdicts": [True] * 3}))
def test_refuse_corrupted_variant(changes):
    from compare_lamp_final_review import summary

    rows = [dict(i=i, **row) for i, row in enumerate(review_rows())]
    rows[1].update(changes)
    with pytest.raises(ValueError):
        summary(rows)
