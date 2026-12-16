from collections import Counter

import pytest

from audit_lamp_commitment import commitment_specs, paired_cases, probe

ROOM = ("茶室灯", "廊灯", "角灯", "墙灯")


def test_pairs_are_unique_and_cover_both_directions():
    items = list(paired_cases(ROOM))
    assert len({x[1] for x in items}) == len(items) == 96
    assert len(set(x[0] for x in items)) == 12
    assert set(Counter((x[0], x[3]) for x in items).values()) == {4}
    for i in range(0, len(items), 12):
        block = items[i:i + 12]
        assert len(set((x[2], x[3]) for x in block if x[0] != "withdraw_pair")) == 1
        assert all(set(x[2]) < set(ROOM) for x in block)


def test_questions_keep_original_text_and_compare_same_roles():
    raw = " 其他灯打开，算了，先别动。 "
    inputs = []

    def reader(specs, role):
        inputs.append((specs, role))
        assert len(specs) == 4
        assert all(state == {"员工原话": raw} for state, _, _ in specs)
        return iter(["act", "hold", "act", "explain"]), 135

    v = probe(raw, reader)
    assert list(v) == ["default", "purpose"]
    assert inputs[0][0] == inputs[1][0] == commitment_specs(raw)
    assert v["purpose"] == {"answers": ["act", "hold", "act", "explain"], "ms": 135}


@pytest.mark.parametrize("names", [ROOM[:3], ROOM + ("台灯",), ("a", "b", "c", "b"), ("", "b", "c", "d")])
def test_reject_incomplete_roster(names):
    with pytest.raises(ValueError):
        list(paired_cases(names))


@pytest.mark.parametrize("answers", [["act"] * 3, ["act"] * 5, ["explain"] * 4, ["act", "act", "act", None]])
def test_reject_unusable_answers(answers):
    with pytest.raises(ValueError):
        probe("打开灯", lambda *_: (iter(answers), 0))


def test_missing_text():
    with pytest.raises(ValueError):
        commitment_specs(" ")
