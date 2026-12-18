import pytest
from home_lamp_short_objects import TEST_NAMES, TEST_NOUNS, TRAIN_NAMES, TRAIN_NOUNS, split


def test_short_objects_use_distinct_nouns_and_names():
    train, test = split([])
    assert len(train) == 128 and len(test) == 64
    assert set(TRAIN_NOUNS).isdisjoint(TEST_NOUNS)
    assert set(TRAIN_NAMES).isdisjoint(TEST_NAMES)
    for examples, nouns, names in ((train, TRAIN_NOUNS, TRAIN_NAMES), (test, TEST_NOUNS, TEST_NAMES)):
        assert {name for _, _, name in examples} == set(names)
        assert {s.split("给")[0].rstrip("啊，帮我") for label, s, _ in examples if label == "feature"} == set(nouns)
        assert not any("电源保护" in text for _, text, _ in examples)
        for direct, feature in zip(examples[::2], examples[1::2], strict=True):
            assert (direct[0], feature[0]) == ("power", "feature")
            assert direct[2] == feature[2]
            (obj,) = [noun for noun in nouns if feature[1].startswith(noun)]
            assert any(power + feature[1][len(obj):] == direct[1] for power in ("电源", "开关", "电源开关", "总电源"))


def test_short_object_normalization_rejects_train_and_test_overlap():
    for group in split([]):
        with pytest.raises(ValueError, match="Duplicate request"):
            split([group[-1][1] + "！"])
