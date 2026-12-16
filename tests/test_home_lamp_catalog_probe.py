import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from home_lamp_catalog_probe import contrasts, families, questions


def test_catalog_options_are_prompt_independent_and_have_the_same_domain():
    names = ["甲灯-1", "乙灯2", "甲灯-2", "乙灯1"]
    assert families(names) == {"甲灯": ("甲灯-1", "甲灯-2"), "乙灯": ("乙灯1", "乙灯2")}
    raw = "把不存在的灯也放到范围内"
    left, right = questions(raw, names)
    assert set(left[2]) == set(right[2]) == {(), tuple(sorted(names)), *families(names).values()}
    assert list(left[2])[0] == list(right[2])[-1] == tuple(sorted(names))
    assert left[0]["员工原话"] == right[0]["员工原话"] == raw
    assert [s[2] for s in questions("打开所有灯", names)] == [left[2], right[2]]


@pytest.mark.parametrize("names", [[], ["同名", "同名"], ["", "灯甲"], [None]])
def test_ambiguous_catalog_is_rejected(names):
    with pytest.raises(ValueError):
        questions("开灯", names)


def test_no_family_contrast_and_excess_options():
    for names in (["灯甲", "灯乙"], ["壁灯1", "壁灯2"], [f"灯{n}组{i}" for n in range(15) for i in (1, 2)]):
        assert not questions("全开", names)


def test_holdout_includes_both_orders_and_all_scope_labels():
    records = list(contrasts())
    assert len(records) == 144
    # Five utterances are shared by all three rooms. The other 19 per room use its names.
    assert len({text for _, text, _ in records}) == 5 + 19 * 3
    for names, text, expected in records:
        assert (names[::-1], text, expected) in records
        assert expected in ("family", "room", "other")
        assert len(questions(text, names)) == 2
