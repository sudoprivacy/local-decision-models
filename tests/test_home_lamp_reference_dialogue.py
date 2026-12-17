import pytest
from home_lamp_reference_dialogue import dialogue_pairs, dialogue_sets, paired_report


def test_unique_matched_speech_sets():
    train, held, replay, test = dialogue_sets()
    assert list(map(len, (train, held, replay, test))) == [2112, 520, 80, 576]
    assert len({text for seq in (train, held, replay, test) for _, _, text in seq}) == 3288
    assert test == [row for pair in dialogue_pairs(test=True) for row in pair]
    for (kind, field, phrase), (hold, other, foil) in dialogue_pairs(test=True):
        assert kind != "hold" and field != "hold" and hold == other == "hold"
        assert phrase != foil
        assert any(name in phrase and name in foil for name in ("露台灯带", "镜面灯", "书桌吊灯", "地面线灯"))


def test_count_whole_pairs_and_report_misses_without_mixing_control_errors():
    a, b = next(dialogue_pairs(test=True))
    yes, no = "/".join(a[:2]), "hold/hold"
    assert paired_report([a, b] * 4, [yes, no, None, None, no, no, yes, yes]) == {
        "pairs": 4, "requests": 2, "controls": 2, "both": 1, "missing": 2, "false_positive": 1,
    }
    for cases, votes in [([], []), ([a], [yes]), ([a, b], [yes]), ([b, a], [no, yes]),
                         ([a, (b[0], b[1], a[2])], [yes, no])]:
        with pytest.raises(ValueError):
            paired_report(cases, votes)
