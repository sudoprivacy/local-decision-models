from collections import Counter

import pytest
from home_family_review_cases import normalized
from home_lamp_speaker_contrasts import FIT_LAMPS, HELD_LAMPS, cases, direct_examples


def test_speaker_splits_hold_out_both_names_and_wording():
    train, held = cases()
    assert len(train) == 216 and len(held) == 96
    assert set(FIT_LAMPS).isdisjoint(HELD_LAMPS)
    assert len({normalized(s) for *_, s in train + held}) == 312
    templates = []
    for part in (train, held):
        templates.append({normalized(raw.replace(name, "某灯")) for _, name, _, raw in part})
        for i in range(0, len(part), 3):
            triple = part[i:i + 3]
            assert [row[0] for row in triple] == ["adopt", "report", "withdraw"]
            assert len({row[1:3] for row in triple}) == 1
            for _, name, action, raw in triple:
                assert ("打开" if action == "turn_on" else "关闭") + name in raw
        counts = Counter((name, op, role) for role, name, op, _ in part)
        assert len(set(counts.values())) == 1
    assert templates[0].isdisjoint(templates[1])


@pytest.mark.parametrize("index", (0, 1))
def test_overlap_with_prior_examples_fails(index):
    phrase = cases()[index][-1][-1]
    with pytest.raises(ValueError, match="Overlapping"):
        cases([" " + phrase + " "])


def test_training_is_balanced_for_each_direction_and_lamp():
    train, held = cases()
    direct = direct_examples([text for *_, text in train + held])
    assert len(direct) == 72
    counts = Counter((lamp, op, role in ("adopt", "direct")) for role, lamp, op, _ in train + direct)
    assert len(counts) == len(FIT_LAMPS) * 4 and set(counts.values()) == {12}
    with pytest.raises(ValueError, match="Overlapping"):
        direct_examples([direct[-1][-1]])
