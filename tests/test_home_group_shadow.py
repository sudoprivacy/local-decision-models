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


def test_group_object_guard_rechecks_original_and_new_groups():
    from home_group_shadow import check_group_object

    proposal = {"action": "turn_off", "target": "group", "members": ["色温灯1", "色温灯3"], "inference_ms": 73}
    for added in [False, True]:
        def check(vote):
            def classify(name):
                assert name == "边灯"
                return vote
            return check_group_object("帮忙关边灯", GROUPS, proposal, proposed_after_clarification=added,
                                      classify=classify)

        assert check(True) == {**PRIOR, "inference_ms": 73}
        assert check(False) is proposal
        assert check(None)["action"] == ("clarify" if added else "turn_off")


def test_incomplete_series_cannot_be_inferred_from_a_mixed_group():
    from home_group_shadow import check_group_object

    candidate = {"action": "turn_on", "target": "group", "members": ["色温灯1", "色温灯2"], "inference_ms": 71}

    def check(text, plan=candidate, added=False):
        return check_group_object(text, GROUPS, plan, proposed_after_clarification=added, classify=lambda _: False)

    assert check("边灯和射灯打开") == {**PRIOR, "inference_ms": 71}
    assert check("边灯１和射灯打开") is candidate
    assert check("只开色温灯1和射灯") is candidate
    assert check("边灯１和射灯打开", added=True)["action"] == "clarify"
    assert check("只开射灯", PRIOR) is PRIOR
    assert check("边灯打开", {**candidate, "members": ["未知", "色温灯1"]})["action"] == "clarify"
    assert check("边灯打开", {**candidate, "members": ["色温灯1", "色温灯1"]})["action"] == "clarify"


@pytest.mark.parametrize("feature", [True, False, None])
@pytest.mark.parametrize("is_new", [True, False])
def test_whole_group_review_checks_both_paths_and_accounts_for_work(feature, is_new):
    from home_group_shadow import review_lamp_group

    verified = {"action": "turn_on", "target": "group", "members": ["色温灯1", "色温灯3"],
                "group": "全部边灯", "inference_ms": 43}
    calls = []

    def judge(questions):
        calls.append(len(questions))
        return ["yes", "yes", "exact", "exact"], 18

    def identify(family):
        calls.append(family)
        return feature

    result = review_lamp_group("打开边灯", GROUPS, PRIOR if is_new else verified, classify=identify,
                               prior_direction="turn_on", specialist="only/on", general="only/on", score=judge)
    assert calls == ([4, "边灯"] if is_new else ["边灯"])
    blocked = feature is True or (is_new and feature is None)
    assert result == {**(PRIOR if blocked else verified), "inference_ms": 61 if is_new else 43}


def test_missing_score_cannot_turn_clarification_into_a_proposal():
    from home_group_shadow import review_lamp_group

    result = review_lamp_group("关边灯", GROUPS, PRIOR, classify=lambda _: pytest.fail("No proposal to check"),
                               prior_direction="unclear", specialist="only/off", general="only/off")
    assert result is PRIOR


@pytest.mark.parametrize("text", ["边灯2都开一下", "边灯２麻烦打开", "给我关边灯 1", "打开色温灯３"])
def test_a_named_member_must_not_silently_gain_siblings(text):
    from home_group_shadow import review_lamp_group

    prior = {"action": "turn_on", "target": "group", "members": ["色温灯1", "色温灯3"], "inference_ms": 79}
    assert review_lamp_group(text, GROUPS, prior, classify=lambda _: False) == {**PRIOR, "inference_ms": 79}


@pytest.mark.parametrize("text, selected, conflict", [
    ("展灯20开一下", [1, 2], True),
    ("展灯20和橱柜灯打开", [2, 3], False),
    ("把展灯2、展灯20全开", [1, 2], False),
    ("展灯2别动，剩余的都开", [2, 3], False),
    ("开全部展灯", [1, 2], False),
    ("开全部展灯和橱柜灯", [2, 3], True),
    ("展灯2和橱柜灯打开", [1, 2, 3], True),
])
def test_matching_numbers_cannot_consume_a_longer_sibling(text, selected, conflict):
    from home_group_shadow import incomplete_series

    lamps = [lamp("展灯2", 1), lamp("展灯20", 2), lamp("橱柜灯", 3)]
    groups = {"全部灯具": lamps, "全部展灯": lamps[:2]}
    assert incomplete_series(text, groups, [lamps[i-1]["label"] for i in selected]) is conflict
