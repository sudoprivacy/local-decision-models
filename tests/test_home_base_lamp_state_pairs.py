"""Ensure the power-vs-preserve split tests meaning, not lamp name or position."""

from collections import Counter

import pytest
from home_base_lamp_mentions import ROLES
from home_base_lamp_state_pairs import examples

CATALOG = ("阅读灯", "吊灯", "夜灯", "台灯")


def test_no_shared_wording_or_family_across_partitions():
    keys = []
    for split in ("train", "held"):
        rows = list(examples(CATALOG, split=split))
        assert len({row.text for row in rows}) == len(rows) == 96
        assert len({row.family for row in rows}) == 4
        phrases = set()
        for row in rows:
            for phrase in row.text.split("，"):
                for name in CATALOG:
                    phrase = phrase.replace(name, "#")
                phrases.add(phrase)
        assert len(phrases) == 12
        keys.append(phrases | {row.family for row in rows})
    assert keys[0].isdisjoint(keys[1])


@pytest.mark.parametrize("split", ["train", "held"])
def test_counterfactual_pair_changes_one_role_and_keeps_both_orders(split):
    rows = list(examples(CATALOG, split=split))
    for pos in range(0, len(rows), 4):
        left, right, keep_left, keep_right = rows[pos : pos + 4]
        assert left.family == right.family == keep_left.family == keep_right.family
        for a, b in ((left, right), (keep_left, keep_right)):
            assert a.text.split("，") == b.text.split("，")[::-1]
            assert a.roles == b.roles
            assert [name in a.text for name in CATALOG] == [bool(role) for role in a.roles]
        assert left.text.split("，")[0] == keep_left.text.split("，")[0]
        (i,) = [i for i in range(4) if left.roles[i] != keep_left.roles[i]]
        assert CATALOG[i] in left.text.split("，")[1]
        assert ROLES[left.roles[i]] in ("on", "off") and ROLES[keep_left.roles[i]] == "preserve"
    for j in range(4):
        counts = Counter(ROLES[r.roles[j]] for r in rows)
        assert counts == dict(absent=48, preserve=12, on=18, off=18)


def test_reject_ambiguous_names():
    with pytest.raises(ValueError, match="overlapping"):
        list(examples(("灯", "吊灯", "夜灯", "台灯"), split="train"))
