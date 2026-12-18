from collections import Counter

import pytest
from home_lamp_order_pairs import HELD, TRAIN, split
from home_lamp_short_pairs import HELD as SHORT_HELD
from home_lamp_short_pairs import TRAIN as SHORT_TRAIN


def test_matching_action_and_object_at_both_word_orders():
    train, held = split([], SHORT_HELD + SHORT_TRAIN)
    for cases, names in ((train, TRAIN), (held, HELD)):
        assert len(cases) == 32 * len(names)
        assert Counter(lamp for _, _, lamp in cases) == {n: 32 for n in names}
        for i in range(0, len(cases), 4):
            block = cases[i:i + 4]
            assert [kind for kind, _, _ in block] == ["power", "feature"] * 2
            assert len({name for _, _, name in block}) == 1
            lamp = block[0][2]
            verb, = [v for v in ("打开", "关闭", "点亮", "熄灭") if v in block[0][1]]
            for j, (_, utterance, _) in enumerate(block):
                assert (utterance.index(verb) < utterance.index(lamp)) == (j < 2)
            for j in (0, 2):
                before, after = block[j][1].split(lamp)
                assert block[j + 1][1].startswith(before + lamp)
                assert block[j + 1][1].endswith(after)
                assert len(block[j + 1][1]) > len(block[j][1])


def test_conflicts_include_original_and_held_phrases():
    for rows in split([], []):
        for _, text, lamp in (rows[0], rows[-1]):
            with pytest.raises(ValueError, match="Fixture"):
                split([], ["  " + lamp])
            with pytest.raises(ValueError, match="utterance"):
                split([" ".join(text) + "。"], [])
