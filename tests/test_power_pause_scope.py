from collections import Counter

import pytest
from home_colloquial_pause import dataset
from home_power_pause_scope import split
from home_spoken_pause_probe import dataset as base


def test_holdout_isolated_from_both_prior_rounds():
    previous = [q for group in (base([]), dataset()) for part in group for _, q in part]
    train, held = split(previous)
    for group, count in ((train, 128), (held, 32)):
        assert Counter(label for label, _ in group) == {"operate": count, "pause": count}
        assert all(group[i][0] == ("pause" if i % 2 else "operate") for i in range(len(group)))
    assert "圆桌吊灯" not in "".join(text for _, text in train)
    with pytest.raises(ValueError, match="Overlapping"):
        split(["  " + held[1][1] + "。"])
