"""No online scene selection or execution in this offline comparison."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_scene_identity import contrasts, identity_questions, probe
from home_decision_provider import TiedDecision

TITLE = "关店离开"
RAW = f"  可以替我运行一遍{TITLE}吗？ "
REGISTERED = [dict(id="closing", name=TITLE, description="关掉店里的照明")]
CHOICE = [True, None, "unclear"]


def test_contrast_coverage():
    names = [TITLE, "读书时光", "晚间休息"]
    cases = list(contrasts(names))
    assert len(cases) == len({raw for _, _, _, raw in cases}) == 168
    for title in names:
        for index in range(8):
            pairs = {label: raw for name, i, label, raw in cases if name == title and i == index}
            assert set(pairs) == {"now", "alternate", "deferred", "reported", "partial", "cancel", "edit"}
            assert all(title in text for text in pairs.values())
            assert all(pairs["now"] in text for k, text in pairs.items() if k != "alternate")


@pytest.mark.parametrize("titles", [[], "abc", [" abc"], [None], ["x", "x"]])
def test_reject_invalid_catalog(titles):
    with pytest.raises(ValueError):
        list(contrasts(titles))


def test_identity_preserves_words_and_reverses_choice_order():
    specs = identity_questions(RAW, TITLE)
    assert all(RAW in state.values() for state, _, _ in specs)
    for i in (0, 2):
        assert list(specs[i][2].items()) == list(reversed(specs[i+1][2].items()))


@pytest.mark.parametrize("raw,action,votes", [
    (TITLE, "clarify_scene", CHOICE), ("另一个", "clarify_scene", CHOICE), (RAW+RAW, "clarify_scene", CHOICE),
    (RAW, "run_scene", CHOICE), (RAW, "delegate", CHOICE), (RAW, "clarify_scene", [True, None, "devices"]),
    (RAW, "clarify_scene", [True, None]), (RAW, "clarify_scene", [False, None, "scene"]),
    (RAW, "clarify_scene", [True, "closing", "unclear"]),
])
def test_do_not_promote_ordinary_incomplete_or_unresolved_inputs(raw, action, votes):
    assert probe(None, raw, REGISTERED, action, votes) is None


def test_do_not_use_single_name_probe_in_larger_catalog():
    other = dict(id="extra", name=TITLE + "副本", description="增强照明")
    assert probe(None, RAW, REGISTERED + [other], "clarify_scene", CHOICE) is None


@pytest.mark.parametrize("fault", [None, 0, 1, 2, 3, 4, 5, 6, 7, 8, "tie", "missing"])
def test_require_all_three_independent_reviews(fault):
    calls = []
    answers = ["operate", "direct", TITLE, "run", "plain", "name", "name", "original", "original"]
    if isinstance(fault, int):
        answers[fault] = "other"

    def tied():
        yield "name"
        raise TiedDecision(0)

    def vote(specs, role):
        calls.append((len(specs), role))
        assert all(RAW in state.values() for state, _, _ in specs)
        if len(calls) == 3 and fault == "tie":
            return tied(), 13
        batch = answers[:len(specs)]
        del answers[:len(specs)]
        if len(calls) == 3 and fault == "missing":
            batch.pop()
        return iter(batch), 13

    result = probe(SimpleNamespace(option_votes=vote), RAW, REGISTERED, "clarify_scene", CHOICE)
    assert result["agreement"] is (fault is None)
    assert result["extra_ms"] == 39
    assert calls == [(1, "purpose"), (4, "default"), (4, "default")]


def test_scope_controls_are_distinct_and_use_the_original_title():
    from compare_scene_identity import scope_controls

    cases = list(scope_controls(TITLE))
    assert len(cases) == len({text for _, _, text in cases}) == 64
    assert sum(group == "immediate" for _, group, _ in cases) == 12
    for i in range(8):
        matches = [(group, text) for j, group, text in cases if j == i]
        assert [group for group, _ in matches] == [
            "immediate", "curtain", "curtain", "light", "light", "contact", "other",
        ]
        initial = matches[0][1]
        assert all(text.startswith(initial) and text != initial for _, text in matches[1:])
    assert all(TITLE in text for _, _, text in cases)


def test_whole_scene_review_preserves_the_unmodified_request():
    from compare_scene_identity import whole_scene_review

    text = RAW + "，不过窗帘保持原样"
    specs = whole_scene_review(text, TITLE)
    assert [list(options) for _, _, options in specs] == [["all", "change"], ["extra", "only"]]
    assert all(state == {"用户原话": text, "场景名": TITLE} for state, _, _ in specs)
