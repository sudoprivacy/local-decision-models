"""The research verifier can assess a whole series only, never rewrite the requested direction."""

from unittest.mock import Mock

import pytest
from home_family_proposal_trial import assess_family, series_for_proposal

LIGHTS = ("壁灯1", "厅灯", "地灯", "壁灯2")
PAIR = ("壁灯2", "壁灯1")


@pytest.mark.parametrize("raw", ["全开壁灯", "给壁灯关了", "  劳驾把壁灯都点亮啊 "])
def test_identity_from_registration_is_independent_of_action_words(raw):
    assert series_for_proposal(raw, LIGHTS, PAIR) == "壁灯"
    assert series_for_proposal(raw, LIGHTS[::-1], PAIR[::-1]) == "壁灯"


@pytest.mark.parametrize("raw,members", [
    ("厅灯开", PAIR), ("开壁灯１", PAIR), ("开壁灯 2", PAIR), ("开壁灯", LIGHTS),
    ("开壁灯", ["壁灯1"]), ("甲类设备和壁灯都开", PAIR), ("关闭壁灯", ["壁灯1", "地灯"]),
    ("壁灯都开", ["壁灯1", "壁灯1"]),
])
def test_no_model_vote_on_wrong_members_or_ambiguous_reference(raw, members):
    pair = Mock()
    assert assess_family(raw, LIGHTS, members, "turn_on", "only/on", pair) is None
    pair.assert_not_called()


def test_inventory_conflicts_are_not_silently_repaired():
    assert series_for_proposal("壁灯", (*LIGHTS, "壁灯3"), PAIR) is None
    assert series_for_proposal("壁灯", (*LIGHTS, "壁灯２"), PAIR) is None
    assert series_for_proposal("壁灯和顶灯", (*LIGHTS, "顶灯1", "顶灯2"), PAIR) is None
    with pytest.raises(ValueError):
        series_for_proposal("壁灯", LIGHTS, ("壁灯1", "未登记"))
    with pytest.raises(ValueError):
        series_for_proposal("壁灯", (*LIGHTS, ""), PAIR)


@pytest.mark.parametrize("vote", [None, "hold/hold", "all/on", "except/on", "only/off"])
def test_cannot_substitute_a_direction_or_group(vote):
    pair = Mock()
    assert assess_family("打开壁灯", LIGHTS, PAIR, "turn_on", vote, pair) == (False, 0)
    pair.assert_not_called()
    assert assess_family("调整壁灯", LIGHTS, PAIR, "brighten", vote, pair) is None


@pytest.mark.parametrize("votes", [("yes", "yes"), ("yes", "no"), ("no", "yes"), ("no", "no")])
def test_use_both_orders_and_retain_original(votes):
    raw = "  壁灯全关  "

    def score(first, second):
        assert first[:2] == second[:2]
        assert first[0]["员工原话"] == raw
        assert first[0]["把这个类别称为甲类后的原话"] == "  甲类设备全关  "
        assert list(first[2]) == list(reversed(second[2]))
        return iter(votes), 130

    assert assess_family(raw, LIGHTS, PAIR, "turn_off", "only/off", score) == (all(v == "yes" for v in votes), 130)
