import pytest
from home_lamp_power_nouns import FEATURES, HOLDOUT_FEATURES, HOLDOUT_NAMES, NAMES, split


def test_disjoint_power_pairs():
    assert set(FEATURES).isdisjoint(HOLDOUT_FEATURES)
    assert set(NAMES).isdisjoint(HOLDOUT_NAMES)
    train, test = split([])
    assert len(train) == 128 and len(test) == 64
    for rows, nouns in ((train, FEATURES), (test, HOLDOUT_FEATURES)):
        for direct, feature in zip(rows[::2], rows[1::2], strict=True):
            assert (direct[0], feature[0]) == ("power", "feature")
            assert direct[2] == feature[2]
            (noun,) = [key for key in nouns if key in feature[1]]
            assert any(feature[1].replace(noun, word) == direct[1] for word in ("电源", "开关", "电源开关"))
        assert all(any(word in text for _, text, _ in rows) for word in nouns)
        assert not any("电源保护" in text for _, text, _ in rows)


def test_power_pairs_disallow_normalized_overlap():
    with pytest.raises(ValueError, match="Repeated text"):
        split([split([])[1][-1][1] + "！"])
