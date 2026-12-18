from collections import Counter

import pytest
from fit_lamp_pause_reviews import examples
from home_lamp_speaker_pause import pairs, splits


def test_direct_and_interrupted_sets_are_paired_and_unique():
    old = examples(["指示灯甲", "演出灯乙", "过道顶灯丙", "橱窗灯丁"])
    train, test = splits(raw for _, _, raw in old)
    for held, data, size in [(False, train, 144), (True, test, 48)]:
        assert Counter(label for label, _ in data) == {"operate": size, "pause": size}
        assert all(direct in pause and name in direct for name, direct, pause in pairs(held))
    assert {name for name, *_ in pairs(False)}.isdisjoint(name for name, *_ in pairs(True))


@pytest.mark.parametrize("held", [True, False])
def test_reserve_each_side_of_a_pair(held):
    name, direct, pause = next(pairs(held))
    for text in (direct, pause):
        with pytest.raises(ValueError, match="Overlapping"):
            list(splits([text.replace(name, " " + name) + "。"]))
