from collections import Counter

import pytest
from home_family_review_cases import normalized
from home_family_room_contrasts import FIT_NAMES, TEST_NAMES, extras, held_out, matched, split


def test_no_name_or_phrase_reuse():
    train, held = split()
    assert not set(FIT_NAMES) & set(TEST_NAMES)
    assert Counter(s for s, _, _ in extras()) == {"all": 132, "only": 168, "hold": 188}
    assert len(train) == 1744 and len(held) == 192
    assert len({normalized(raw) for _, _, raw in train + held}) == len(train + held)
    assert not any(name in raw for name in TEST_NAMES for _, _, raw in train)
    assert Counter(s for s, _, _ in held) == {"all": 56, "only": 40, "hold": 88, "except": 8}


@pytest.mark.parametrize("samples", [extras, held_out])
def test_each_action_has_a_matched_direction(samples):
    counts = Counter((s, d) for s, d, _ in samples())
    for scope in ("all", "only", "except"):
        assert counts[scope, "on"] == counts[scope, "off"]
    assert all((s == "hold") == (d == "hold") for s, d, _ in samples())


def test_same_wording_distinguishes_whole_series_and_one_member():
    assert list(matched(("窗灯",), ("满屋灯",), (("打开{}", "关上{}"),))) == [
        ("all", "on", "打开满屋灯"), ("only", "on", "打开窗灯"), ("hold", "hold", "打开窗灯1"),
        ("all", "off", "关上满屋灯"), ("only", "off", "关上窗灯"), ("hold", "hold", "关上窗灯1"),
    ]


@pytest.mark.parametrize("source", [extras, held_out])
def test_reject_normalized_archived_input(source):
    scope, direction, text = next(iter(source()))
    with pytest.raises(ValueError, match="disjoint"):
        split([(scope, direction, "  " + text + " ")])
