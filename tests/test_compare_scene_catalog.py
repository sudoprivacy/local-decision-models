from collections import Counter

import pytest
from compare_scene_catalog import catalog_cases, identity_questions, keep_nomination


def test_catalog_orders_change_position_only():
    rows = list(catalog_cases())
    assert len(rows) == 174
    pairs = rows[:160]
    for first, second in zip(pairs[::2], pairs[1::2], strict=True):
        assert first[0] == second[0][::-1]
        assert first[1:] == second[1:]
        assert first[0][0] in first[0][1]
        if first[3] is not None:
            assert first[3] in first[0] and first[3] in first[1]
        else:
            assert first[2] in {"other", "later", "version"}
    assert Counter(case[2] for case in pairs) == {
        "base": 48, "registered_variant": 48, "version": 24, "later": 16, "other": 24,
    }
    assert all(names == ("下班离场",) for names, *_ in rows[160:])


def test_identity_preserves_full_request_and_alternates_order():
    raw = "能不能帮我执行大厅迎宾夏季版？"
    forward, reverse = identity_questions(raw, "大厅迎宾")
    assert forward[0] == {"原话": raw, "原场景名称": "大厅迎宾"}
    assert forward == reverse
    assert list(forward[2]) == list(reversed(reverse[2])) == ["original", "different"]


@pytest.mark.parametrize("votes", [
    [], ["original"], ["original", "different"], ["different", "original"], ["different", "different"],
    ["original", "original", "different"], ["unknown", "unknown"],
])
def test_only_agreement_keeps_nomination(votes):
    assert not keep_nomination("执行午间休息", "午间休息", votes)


def test_nomination_requires_grounded_name():
    votes = ["original", "original"]
    assert keep_nomination("执行午间休息", "午间休息", votes)
    assert keep_nomination("午间休息", "午间休息", [])
    assert not keep_nomination("执行午间休息", "午间休息副本", votes)
    assert not keep_nomination("午间休息结束再开午间休息", "午间休息", votes)
    assert not keep_nomination("", "", votes)


def test_complete_title_stays_intact_and_only_the_matched_span_is_annotated():
    from compare_scene_catalog import span_questions

    raw = "能不能运行午后休息副本的新版本"
    (marked, swapped), (anonymous, swapped_again) = span_questions(raw, "午后休息副本")
    assert marked[0] == {
        "原话": raw, "完整登记名称": "午后休息副本", "名称前原文": "能不能运行", "名称后原文": "的新版本",
    }
    assert anonymous[0] == {"原话": raw, "将完整登记名标作甲后的原话": "能不能运行甲的新版本", "原场景名称": "甲"}
    for left, right in ((marked, swapped), (anonymous, swapped_again)):
        assert left == right
        assert list(left[2]) == list(reversed(right[2])) == ["original", "different"]


@pytest.mark.parametrize("raw,title", [("夜读夜读", "夜读"), ("关灯", "夜读"), ("测试", ""), (None, "待客")])
def test_reject_errors_in_offset_calculation(raw, title):
    from compare_scene_catalog import span_questions

    with pytest.raises(ValueError):
        span_questions(raw, title)


def test_object_only_probes_balance_runs_and_additional_versions_per_name():
    from compare_scene_catalog import span_probes

    probes = list(span_probes())
    assert len(set(probes)) == len(probes) == 48
    assert set(Counter((name, want) for name, _, want in probes).values()) == {4}
    assert all(raw.count(title) == 1 for title, raw, _ in probes)
