from collections import Counter

import pytest

from audit_group_attributes import contrast_cases, score
from home_lamp_coverage import complete_group_specs
from home_lamp_effects import uniform_power_spec

ROOM = ("走廊灯", "吊灯", "背景灯一", "橱柜灯")


def test_unique_contrasts_and_same_targets():
    cases = list(contrast_cases(ROOM))
    assert len(cases) == 192
    # "room" is repeated with the same roster. Weight each distinct item only once.
    assert len(set(cases)) == 144
    assert Counter(k for k, *_ in set(cases)) == {
        "pair": 8, "except": 8, "room": 2, "unchanged": 18,
        "value": 18, "temperature": 18, "curtain": 18, "deny": 18, "quoted": 18, "later": 18,
    }
    for i in range(0, len(cases), 8):
        assert len({row[2:] for row in cases[i:i + 8]}) == 1


def test_original_three_ballots_unchanged_no_substitution():
    raw = " 麻烦把两盏灯一起打开，别调光。 "
    state = {"员工原话": raw, "待核对设备类别": "灯具", "选中的组": "本次选定的灯具",
             "将被操作的全部设备": list(ROOM[:2]), "其余会保持原状的灯": list(ROOM[2:])}
    calls = []

    def run(specs, adapter):
        assert adapter == "default"
        assert len(specs) == 4
        assert all(state["员工原话"] == raw for state, _, _ in specs)
        assert specs[:3] == complete_group_specs(raw, state, "turn_on")
        calls.append(specs)
        return iter(["exact", "different", "exact", "exact"]), 14

    results = score(raw, ROOM, ROOM[:2], "turn_on", run)
    assert calls[0][-1] == uniform_power_spec(raw)
    assert len({c[-1][1] for c in calls}) == 4
    assert results == [(["exact", "different", "exact", "exact"], 14)] * 4


@pytest.mark.parametrize("targets", [ROOM[:1], ("小灯", ROOM[0]), (ROOM[1], ROOM[1])])
def test_invalid_target_sets(targets):
    with pytest.raises(ValueError):
        score("打开", ROOM, targets, "turn_on", None)


@pytest.mark.parametrize("votes", [["exact"] * 3, ["exact"] * 5, ["exact", "exact", "exact", "other"]])
def test_incomplete_result_never_counted(votes):
    with pytest.raises(ValueError):
        score("打开", ROOM, ROOM, "turn_on", lambda *a: (votes, 1))
