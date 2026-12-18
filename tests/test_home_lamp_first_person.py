from collections import Counter

import pytest
from home_family_review_cases import normalized
from home_lamp_first_person import speaker_pairs
from home_lamp_speaker_contrasts import cases, direct_examples


def test_first_person_contrasts_exclude_preceding_round_and_release_prompts():
    old_train, old_held = cases()
    reserved = [r[-1] for r in old_train + old_held + direct_examples(())]
    reserved.extend(["我说现在打开办公室演示灯", "同事提了个建议，我决定采纳，请你现在打开办公室演示灯"])
    train, held = speaker_pairs(reserved)
    assert (len(train), len(held)) == (192, 80)
    assert {n for _, n, _, _ in train}.isdisjoint(n for _, n, _, _ in held)
    frames = []
    for rows in (train, held):
        frames.append({normalized(t.replace(n, "灯")) for _, n, _, t in rows})
        assert len(set(Counter((r, n, a) for r, n, a, _ in rows).values())) == 1
        for i in range(0, len(rows), 2):
            a, b = rows[i:i + 2]
            assert a[0] == "speaker" and b[0] == "mention"
            assert a[1:3] == b[1:3]
            for _, n, op, text in (a, b):
                assert text.count(("打开" if op == "turn_on" else "关闭") + n) == 1
    assert frames[0].isdisjoint(frames[1])


@pytest.mark.parametrize("part", [0, 1])
def test_first_person_rejects_reserved_strings(part):
    s = speaker_pairs([])[part][0][-1]
    with pytest.raises(ValueError, match="Overlapping first-person"):
        speaker_pairs([" " + s + " "])
