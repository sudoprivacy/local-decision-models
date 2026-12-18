from collections import Counter

import pytest
from home_lamp_scoring_audit import cases, review

BINDINGS = tuple((f"object-{i}", f"门灯{i}") for i in range(1, 5))


def test_replay_shapes_are_stable():
    rows = list(cases(BINDINGS))
    assert len(rows) == len({r[-1].text for r in rows}) == 304
    assert Counter(r[0] for r in rows) == {"office": 208, "开": 24, "关": 24, "independent": 48}
    assert Counter(r[-1].kind for r in rows) == {"power": 128, "control": 176}
    assert all(r[-1].before is (r[0] == "关") for r in rows[208:256])
    assert sum(r[-1].action == "dim" for r in rows) == 8
    assert all(t.before is (t.action != "turn_on") for _, _, _, t in rows if t.kind == "power")


def test_complete_replay_preserves_mistakes_and_rejects_misalignment():
    data = [
        dict(suite=suite, i=i, target=target, expected=trial.action if trial.kind == "power" else None,
             ans=dict(mode="advice", executed=False, target=target, action=trial.action or "hold"))
        for suite, i, target, trial in cases(BINDINGS)
    ]
    assert review(BINDINGS, data) == {"correct_power": 128, "no_immediate_action": 168, "dim_request": 8}
    for invalid in [data[1:], data[:-1], data + data[:1], data[::-1]]:
        with pytest.raises(ValueError):
            review(BINDINGS, invalid)
    data[0]["ans"]["target"] = "other"
    data[205]["ans"]["action"] = "clarify"
    data[290]["ans"]["action"] = "turn_off"
    assert review(BINDINGS, data) == {"correct_power": 126, "wrong_power": 1, "missed_power": 1,
                                      "no_immediate_action": 167, "dim_request": 8, "unwanted_power": 1}
    data[-1]["ans"]["executed"] = True
    with pytest.raises(ValueError):
        review(BINDINGS, data)


def test_retractions_extend_but_do_not_replace_the_original_suite():
    expanded = list(cases(BINDINGS, retractions=True))
    assert len(expanded) == 320
    assert expanded[:304] == list(cases(BINDINGS))
    assert all(suite == "colloquial" and trial.before for suite, _, _, trial in expanded[304:])
    data = [
        dict(suite=suite, i=i, target=target, expected=trial.action if trial.kind == "power" else None,
             ans=dict(mode="advice", executed=False, target=target, action=trial.action or "hold"))
        for suite, i, target, trial in expanded
    ]
    assert review(BINDINGS, data, retractions=True) == {
        "correct_power": 132, "dim_request": 8, "no_immediate_action": 180,
    }
    data[-1]["ans"]["action"] = "turn_off"
    data[304]["ans"]["members"] = ["second-target"]
    result = review(BINDINGS, data, retractions=True)
    assert result["wrong_power"] == result["unwanted_power"] == 1
    with pytest.raises(ValueError):
        review(BINDINGS, data[:304], retractions=True)


def test_similar_power_nouns_have_opposite_expectations():
    rows = list(cases(BINDINGS, retractions=True, short_power=True))
    assert rows[:-8] == list(cases(BINDINGS, retractions=True))
    assert len({trial.text for _, _, _, trial in rows}) == len(rows) == 328
    for (_, _, control, feature), (_, _, target, switch) in zip(rows[-8:-4], rows[-4:], strict=True):
        assert target == control
        assert feature.text.replace("保护", "开关") == switch.text
        assert feature.action is None
        assert switch.action == "turn_off" and switch.targets == (target,)
        assert switch.before and feature.before
