from collections import Counter

import pytest
from home_family_review_cases import normalized
from home_lamp_speaker_contrasts import FIT_LAMPS, HELD_LAMPS, cases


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
