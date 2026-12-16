"""Synthetic contrast and hold-out integrity checks."""
import json
from collections import Counter

import pytest

from lamp_reference_partitions import partitions
from prepare_lamp_multi_reference import bundle, contrasting_turns
from prepare_lamp_balanced import orientations


@pytest.mark.parametrize("held, size", [(False, 160), (True, 120)])
def test_same_mentions_have_different_targets(held, size):
    rows = list(contrasting_turns(held))
    assert len({r["text"] for r in rows}) == size
    assert Counter(r["scope"] for r in rows) == {0: 12 * size // 20, 1: size // 20,
                                                2: 4 * size // 20, 3: 3 * size // 20}
    for row in rows:
        assert len(partitions(row["text"], row["names"])) >= 2
        a, b = list(orientations(row))
        assert [item["gold"] for item in a["questions"]] == [item["gold"] for item in b["questions"]]
        assert (len(a["questions"]) == 1) is (row["scope"] != 0)
    for index in range(0, size, 20):
        sample = rows[index:index + 20]
        assert all(len(r["want"].replace(".", "")) == 2 for r in sample[:6])
        assert all(len(r["want"].replace(".", "")) == 1 for r in sample[8:11])
        assert set(sample[11]["want"]) == {".", "+", "-"}


def test_no_held_case_leaks_and_order_is_reproducible():
    package = bundle()
    assert package == bundle()
    assert len(package["train.jsonl"].splitlines()) == 320
    assert len(json.loads(package["held.private.json"])) == 120
    with pytest.raises(ValueError):
        bundle([next(contrasting_turns(False))])
    with pytest.raises(ValueError):
        bundle([dict(text="测试重名", names=next(contrasting_turns(False))["names"])])
