"""Exercise split integrity, reload and a veto that cannot add a power step."""

from copy import deepcopy
from dataclasses import replace

import home_base_delegation_readout as intent
import home_base_readout_pack as pack
import home_base_report_adoption as ra
import pytest
import torch

from ldm.home_base import Device, Room

ROOM = Room("测试间", (Device("甲灯", "lamp"), Device("乙灯", "lamp"), Device("丙灯", "lamp")))
HELD = ["请调整甲灯和乙灯"]
PARENT = "d" * 64


def contrast(text):
    reported = f"甲方发来请求，“{text}”"
    return ra.Contrast(text, reported, reported + "。请你立即照办。", reported + "。先别做。")


GROUPS = [contrast("打开甲灯，关闭乙灯"), contrast("关掉丙灯，点亮乙灯")]


def test_mask_uses_references_not_literal_words():
    a, b = "现在打开甲灯，关闭乙灯", "现在打开乙灯，关闭丙灯"
    assert ra._counts(ROOM, a) == ra._counts(ROOM, b)
    assert ra.layout.identify(ROOM, a).binding != ra.layout.identify(ROOM, b).binding
    for c in ("打开甲灯，关闭乙灯，现在", "关闭甲灯，打开乙灯", "现在打开甲灯，关闭乙灯？"):
        assert ra._counts(ROOM, a) != ra._counts(ROOM, c)


def test_offline_inference_matches_reloaded_model(tmp_path):
    split = ra.freeze(ROOM, GROUPS, HELD, parent=PARENT)
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with pytest.raises(ValueError, match="changed_adoption"):
            ra.train(ROOM, GROUPS[::-1], HELD, parent=PARENT, contract=split)
        model = ra.train(ROOM, GROUPS, HELD, parent=PARENT, contract=split)
        path = tmp_path / "private.safetensors"
        data = pack.serialize(model)
        path.write_bytes(data)
        restored = pack.restore(path, ra.sha(data), split)
        votes = ra.predict(restored, ROOM, HELD, contract=split)
        assert votes == ra.predict(model, ROOM, HELD, contract=split)
        assert votes[0].binding == ra.layout.identify(ROOM, HELD[0]).binding
        with pytest.raises(ValueError, match="wrong_feature_contract"):
            ra.predict(model, ROOM, HELD, contract=PARENT)
        with pytest.raises(ValueError, match="two_lamps_required"):
            ra.predict(model, ROOM, ["只开甲灯"], contract=split)
    finally:
        torch.set_num_threads(old)


@pytest.mark.parametrize(
    ("group", "held", "error"),
    [
        ([], HELD, "inputs"),
        ([None], HELD, "contrast"),
        (GROUPS, [], "inputs"),
        (GROUPS * 2, HELD, "duplicate"),
        (GROUPS, HELD * 2, "duplicate"),
        (GROUPS, ["打开乙灯，关闭甲灯"], "overlapping"),
        (GROUPS, ["打开甲灯关闭丙灯"], "overlapping"),
        (GROUPS, ["打开甲灯，关闭甲灯"], "two_lamps"),
        ([replace(GROUPS[0], adopted="别的内容")], HELD, "unmatched"),
        ([replace(GROUPS[0], deferred="")], HELD, "unmatched"),
        ([replace(GROUPS[0], deferred=GROUPS[0].adopted + "！")], HELD, "contradictory"),
    ],
)
def test_reject_leakage_and_inconsistent_supervision(group, held, error):
    with pytest.raises(ValueError, match=error):
        ra.freeze(ROOM, group, held, parent=PARENT)


@pytest.fixture
def request_pair():
    e = ra.layout.identify(ROOM, HELD[0])
    r = ra.edits.Reading(e.binding, PARENT, e.names, "now", ("on", "off"), "both", None, ("on", "off"))
    plan = dict(
        schema="home.turn.experiment.v1",
        mode="advice",
        executed=False,
        inference_ms=1,
        request_binding="a" * 64,
        steps=[dict(device="甲灯", operation="on"), dict(device="乙灯", operation="off")],
        preserve=[],
        route="write",
    )
    kw = dict(
        design=PARENT,
        opinion=intent.Opinion(e.binding, "b" * 64, 0.5),
        expected="b" * 64,
        vote=ra.Vote(e.binding, "c" * 64, 1.0),
        contract="c" * 64,
    )
    return plan, e, r, kw


@pytest.mark.parametrize("score", [0.0, 0.1, -1.0])
def test_only_withhold_existing_plan(request_pair, score):
    plan, e, r, kw = request_pair
    kw["vote"] = replace(kw["vote"], margin=score)
    original = deepcopy(plan)
    assert ra.review(plan, e, r, **kw) is (score <= 0)
    assert not ra.review(dict(plan, route="stop", steps=[]), e, r, **kw)
    assert ra.review(dict(plan, steps=plan["steps"][:1]), e, r, **kw)
    assert ra.review(plan, e, replace(r, task="cancel"), **kw)
    kw["opinion"] = replace(kw["opinion"], margin=-0.1)
    assert ra.review(plan, e, r, **kw)
    assert plan == original


@pytest.mark.parametrize(
    "patch",
    [
        dict(binding="a" * 64),
        dict(contract="0" * 64),
        dict(margin=True),
        dict(margin=float("nan")),
        dict(margin=float("inf")),
    ],
)
def test_require_vote_bound_to_original_utterance(request_pair, patch):
    plan, e, r, kw = request_pair
    kw["vote"] = replace(kw["vote"], **patch)
    with pytest.raises(ValueError, match="unbound"):
        ra.review(plan, e, r, **kw)


def test_specialist_cannot_overrule_a_stop_or_reuse_a_vote(request_pair):
    plan, e, r, kw = request_pair
    kw.update(specialist=ra.Vote(e.binding, "f" * 64, 0.5), specialist_contract="f" * 64)
    assert not ra.review_opposed(plan, e, r, **kw)
    assert ra.review_opposed(plan, e, replace(r, task="report"), **kw)
    assert ra.review_opposed(plan, e, r, **dict(kw, vote=replace(kw["vote"], margin=-1.0)))
    assert ra.review_opposed(plan, e, r, **dict(kw, specialist=replace(kw["specialist"], margin=0.0)))
    with pytest.raises(ValueError, match="duplicate"):
        ra.review_opposed(plan, e, r, **dict(kw, specialist=kw["vote"], specialist_contract=kw["contract"]))
    with pytest.raises(ValueError, match="unbound"):
        ra.review_opposed(plan, e, r, **dict(kw, specialist=replace(kw["specialist"], binding="a" * 64)))


def test_specialist_abstains_outside_opposed_power(request_pair):
    plan, e, r, kw = request_pair
    kw.update(specialist=ra.Vote(e.binding, "f" * 64, -0.5), specialist_contract="f" * 64)
    both = dict(plan, steps=[dict(s, operation="on") for s in plan["steps"]])
    hold = dict(plan, steps=plan["steps"][:1], preserve=["乙灯"])
    assert not ra.review_opposed(both, e, replace(r, powers=("on", "on")), **kw)
    assert not ra.review_opposed(hold, e, replace(r, scope="withdraw", first_active=True), **kw)
    assert not ra.review_opposed(dict(plan, route="stop", steps=[]), e, r, **kw)
    assert ra.review_opposed(hold, e, r, **kw)
    assert ra.review_opposed(
        hold,
        e,
        replace(r, scope="withdraw", first_active=True),
        **dict(kw, vote=replace(kw["vote"], margin=-0.1)),
    )
