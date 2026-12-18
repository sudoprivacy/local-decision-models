from collections import Counter

import pytest
from home_family_review_cases import assert_disjoint, challenge_cases
from home_family_review_pairs import partitions
from home_family_room_contrasts import split
from home_group_scope_audit import SERIES, cases, compare, mentioned_series


def test_blind_inputs_are_unique_and_separate():
    fit, held = split()
    test = [(scope, direction, text) for _, scope, direction, text in cases()]
    assert len(test) == 160
    assert_disjoint(test, fit + held + partitions()[1] + list(challenge_cases()))
    assert not any(n in t for n in SERIES for _, _, t in fit)
    assert Counter(s for s, _, _ in test) == {"only": 40, "all": 40, "except": 8, "hold": 72}


@pytest.mark.parametrize("phrase", ["柜边光", "先别动柜边光", "柜边光2现在开了吗", "柜边光之外都关掉"])
def test_mention_does_not_create_an_action(phrase):
    inventory = ["柜边光１", "柜边光２", "天花灯"]
    assert mentioned_series(phrase, inventory) == {"柜边光"}
    assert compare(phrase, inventory, None, "all/off") is None
    assert compare(phrase, inventory, "hold/hold", "all/on") == "hold/hold"


def test_multiple_or_ambiguous_families():
    inventory = ["柜边光1", "柜边光2", "天花灯-1", "天花灯-2"]
    assert compare("天花灯和柜边光", inventory, "only/on", "all/on") is None
    assert compare("全屋照明", inventory, "only/on", None) is None
    assert compare("全屋照明", inventory, "only/on", "all/off") == "all/off"
    assert not mentioned_series("柜边光", ["柜边光1", "天花灯2"])
    with pytest.raises(ValueError):
        mentioned_series("柜边光", ["柜边光1", "柜边光１"])
