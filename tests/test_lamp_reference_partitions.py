"""The comparison is by original identity, never discovery index or a fixed room."""
from itertools import permutations
import json

import pytest

from lamp_reference_partitions import Part, ballot, labeled, paired_questions, partitions, score_views
from prepare_lamp_partitions import challenges, examples, freeze


NAMES = ["吊灯2", "画灯", "吊灯1", "小画灯"]


def view(*choices):
    return [{"probs": [float(i == choice) for i in range(3 if j else 4)]}
            for j, choice in enumerate(choices)]


def test_longest_name_and_numbered_family_are_disjoint():
    assert partitions("小画灯跟吊灯", NAMES) == (
        Part(("小画灯",), ("小画灯",)), Part(("吊灯",), ("吊灯1", "吊灯2")), Part((), ("画灯",)),
    )
    assert partitions("吊灯2，吊灯2", NAMES) == (
        Part(("吊灯2",), ("吊灯2",)), Part((), ("吊灯1", "小画灯", "画灯")),
    )


def test_family_with_a_distinct_exception():
    text = "吊灯都关掉，吊灯2留着。"
    assert partitions(text, NAMES) == (
        Part(("吊灯",), ("吊灯1",)), Part(("吊灯", "吊灯2"), ("吊灯2",)),
        Part((), ("小画灯", "画灯")),
    )
    content = view(0, 2, 0, 0)
    for ordering in permutations(NAMES):
        plan = score_views(text, ordering, [content, content])
        assert dict(zip(ordering, plan["stable"], strict=True)) == dict(zip(NAMES, "..-.", strict=True))
        assert plan["order_changed"] is False


def test_inventory_only_provides_questions_not_directions():
    actions = ("请打开", "请关闭", "先别动", "明天再开", "请把这句话念出来")
    assert len({json.dumps(ballot(a + "小画灯", NAMES)["questions"]) for a in actions}) == 1
    text = "  念一下「小画灯」\n"
    for i, question in enumerate(paired_questions(text, NAMES)):
        state = json.loads(question["messages"][0]["content"])
        assert state["员工原话"] == text
        assert state["可直接开关的房间灯具"] == (NAMES[::-1] if i else NAMES)
        assert "gold" not in str(question)
    passive = view(2, 1, 1)
    assert score_views(text, NAMES, [passive, passive])["stable"] is None


def test_slots_cannot_hide_a_member_difference_or_missing_readout():
    text = "画灯和吊灯"
    first, second = view(0, 2, 1, 0), view(0, 2, 0, 0)
    result = score_views(text, NAMES, [first, second])
    assert result["stable"] is None and result["order_changed"] is True
    assert [r["plan"] for r in result["views"]] == ["+-+.", ".-.."]
    with pytest.raises(ValueError):
        score_views(text, NAMES, [first])
    with pytest.raises(ValueError):
        score_views(text, NAMES, [first, second[:-1]])
    tied = view(0, 2, 1, 0)
    tied[2]["probs"] = [0, 0.5, 0.5]
    assert score_views(text, NAMES, [tied, tied])["stable"] is None


@pytest.mark.parametrize("raw,names", [
    ("", NAMES), ("画灯", []), ("画灯", ["画灯", "画灯"]), ("画灯", ["", "画灯"]),
    ("吊灯12", NAMES), ("吊灯３", NAMES), ("灯", ["灯", "灯1", "灯2"]),
])
def test_unresolved_inventory_is_not_broadened(raw, names):
    with pytest.raises(ValueError):
        partitions(raw, names)


def test_unexpressible_goal_does_not_poison_teacher():
    with pytest.raises(ValueError):
        labeled("开着照明", NAMES, 0, ".+..")
    with pytest.raises(ValueError):
        labeled("画灯", NAMES, 2, ".+..")


def test_every_synthetic_plan_round_trips_with_opposite_rosters():
    for row in [*examples(False), *examples(True), *challenges()]:
        text, names, want = row["text"], row["names"], row["want"]
        views = []
        for order in (names, names[::-1]):
            target = want[::-1] if want and order != names else want
            original = labeled(text, order, row["scope"], target)
            views.append(view(*(q["gold"] for q in original["questions"])))
        got = score_views(text, names, views)
        assert got["stable"] == want
        assert not got["order_changed"]


def test_seal_rejects_data_leak_and_keeps_the_original_inputs(tmp_path):
    with pytest.raises(ValueError):
        freeze(tmp_path / "duplicate", list(examples(False)))
    spec = freeze(tmp_path / "first", challenges())
    assert spec == freeze(tmp_path / "second", challenges())
    assert (spec["steps"], spec["examples"], spec["held_count"]) == (96, 384, 96)
    with pytest.raises(FileExistsError):
        freeze(tmp_path / "first", challenges())
