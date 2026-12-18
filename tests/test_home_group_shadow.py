from itertools import product

import pytest
from home_group_shadow import review_series


def lamp(name, n):
    return {"product_type": 3, "online": True, "display_name": name, "label": f"色温灯{n}"}


LAMPS = [lamp("边灯1", 1), lamp("射灯", 2), lamp("边灯2", 3), lamp("小灯", 4)]
GROUPS = {"全部灯具": LAMPS, "全部边灯": LAMPS[::2]}
PRIOR = {"target": "clarify", "action": "clarify", "inference_ms": 43}


def run(raw="两条边灯都给我点上", groups=GROUPS, original=PRIOR, **kwargs):
    opts = dict(device_class="lamp", prior_direction="turn_on", specialist="only/on", general="only/on",
                score=lambda _: pytest.fail("An ineligible proposal was scored"))
    return review_series(raw, groups, original, **{**opts, **kwargs})


@pytest.mark.parametrize("text", [
    "开边灯2", "边灯１和边灯２", "边灯和射灯一起开", "点亮全部设备", "开边灯和色温灯3", "边灯改名为甲类设备",
])
def test_never_expand_named_single_or_other_group(text):
    assert run(raw=text) is PRIOR


@pytest.mark.parametrize("kw", [
    {"device_class": "panel"}, {"specialist": None}, {"specialist": "hold/hold"},
    {"general": "all/on"}, {"general": "only/off"}, {"general": None}, {"prior_direction": "turn_off"},
    {"prior_direction": None}, {"original": {**PRIOR, "reason": "tied_model_scores"}},
    {"original": {**PRIOR, "action": "keep"}}, {"original": {**PRIOR, "target": "group"}},
    {"original": {**PRIOR, "action": "hold"}}, {"original": {**PRIOR, "members": ["色温灯1"]}},
])
def test_no_change_to_a_noneligible_request(kw):
    assert run(**kw) is kw.get("original", PRIOR)


def test_partial_or_stale_binding():
    stale = {**LAMPS[0], "online": False}
    assert run(groups={**GROUPS, "全部边灯": [LAMPS[0], LAMPS[1]]}) is PRIOR
    assert run(groups={**GROUPS, "全部边灯": [stale, LAMPS[2]]}) is PRIOR
    assert run(groups={"全部灯具": [stale, *LAMPS[1:]], "全部边灯": [stale, LAMPS[2]]}) is PRIOR


@pytest.mark.parametrize("bits", list(product([True, False], repeat=4)))
def test_only_unanimous_model_ballots_can_propose_a_whole_series(bits):
    def probe(specs):
        assert len(specs) == 4
        assert all(s[0]["员工原话"] == "两条边灯都给我点上" for s in specs)
        for first, second in (specs[:2], specs[2:]):
            assert first[:2] == second[:2]
            assert list(first[2]) == list(reversed(second[2]))
        assert specs[2][0]["立即打开"] == ["边灯1", "边灯2"]
        assert specs[2][0]["不动"] == ["射灯", "小灯"]
        return (list(s[2])[int(ok != (i % 2 == 0))] for i, (ok, s) in enumerate(zip(bits, specs))), 120

    result = run(score=probe)
    assert result["inference_ms"] == 163
    if all(bits):
        assert result["members"] == ["色温灯1", "色温灯3"]
        assert result["group"] == "全部边灯" and result["action"] == "turn_on"
    else:
        assert result == {**PRIOR, "inference_ms": 163}


def test_off_direction_and_no_guess_on_abstention():
    def probe(specs):
        assert specs[2][0]["立即关闭"] == ["边灯1", "边灯2"]
        return ["yes", "yes", "exact", "exact"], 30

    assert run(raw="请关掉边灯", specialist="only/off", general="only/off",
               prior_direction="unclear", score=probe)["action"] == "turn_off"
