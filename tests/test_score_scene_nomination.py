import pytest
from score_scene_nomination import choices, resolve


def test_reversed_options_for_all_mentions():
    raw = "执行早班副本"
    indices, specs = choices(raw, ["下班", "早班", "早班副本"])
    assert indices == [1, 2]
    assert [spec[0]["员工原话"] for spec in specs] == [raw] * 4
    assert [spec[0]["名称后原文"] for spec in specs] == ["副本", "副本", "", ""]
    assert [list(spec[-1]) for spec in specs] == [[True, False], [False, True]] * 2
    assert resolve(indices, [False, False, True, True]) == ("selected", 2)
    assert resolve(indices, [True, True, False, False]) == ("selected", 1)
    assert resolve(indices, [True, True, False, True]) == ("disagree", None)
    assert resolve(indices, [True, True, True, True]) == ("conflict", None)
    assert resolve(indices, [False] * 4) == ("negative", None)


def test_exclude_incomplete_ballots():
    assert choices("开灯", ["午间休息"]) == ([], [])
    assert resolve([], []) == ("no_span", None)
    for votes in ([], [True], [1, 1], [True, False, False], [None, None]):
        with pytest.raises(ValueError):
            resolve([1], votes)
    for catalog in ([], ["早班", "早班"], [""], [None]):
        with pytest.raises(ValueError):
            choices("早班", catalog)
