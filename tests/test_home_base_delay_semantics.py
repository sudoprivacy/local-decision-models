"""A private synthetic semantic review can decline a delay, never grant or edit one."""

from dataclasses import replace
from functools import partial

import pytest
import torch
from test_home_base_delay_local import api as api
from test_home_base_delay_local import setup_replay
from test_home_base_delay_local import source as source

from ldm.mentor import preview


@pytest.fixture
def sem(api):
    import home_base_delay_semantics as sem

    return sem


@pytest.mark.parametrize("prefix", ["定时", "延时", "倒计时", "延时  "])
@pytest.mark.parametrize(("han", "seconds"), [("七分钟", 420), ("十五秒", 15), ("半分钟", 30)])
def test_duration_introducers(api, source, prefix, han, seconds):
    room = api._room(source)
    assert api.roles.seconds(room, f"窗灯{prefix}{han}后开") == seconds
    assert api.roles.seconds(room, f"窗灯{prefix}{seconds}秒后开") == seconds


@pytest.mark.parametrize(
    "phrase",
    ["三小时七分钟", "十时五分钟", "十四时 五分钟", "五分十秒", "第七分钟", "约十五秒", "延时两分钟半"],
)
def test_clock_and_compound_durations_remain_ambiguous(phrase):
    with pytest.raises(preview.Rejected):
        preview._local_amount_text(phrase + "关圆灯")


@pytest.mark.parametrize(
    "text", ["十点十五分关圆灯", "延时五秒再过七分钟开圆灯", "十秒开圆灯，再等五秒关圆灯", "打开圆灯"]
)
def test_only_one_bound_duration(sem, api, source, text):
    with pytest.raises(ValueError, match="missing_single_delay"):
        sem.encode(api._room(source), text)


def test_features_mask_registered_names_not_qualifiers_or_coreference(sem, source, api):
    def encode(text):
        a, b = api.spellings(source, api.rooms._registered_names(source), text)
        value = sem.encode(a.room, a.text)
        assert value == sem.encode(b.room, b.text)
        return value

    a = encode("延时五秒后开甲号灯1，甲号灯10不变")
    assert a == encode("延时 12分钟后开窗灯，圆灯不变。")
    assert a != encode("延时五秒内开窗灯，圆灯不变")
    assert a != encode("延时五秒后开窗灯的定时功能，圆灯不变")
    assert a != encode("延时五秒后开窗灯，窗灯不变")


def inputs(sem, room):
    def x(t):
        return sem.encode(room, t)

    pairs = [
        (x("五秒后开窗灯"), x("五秒后开窗灯的模式"), "attribute"),
        (x("七秒后关圆灯"), x("七秒内关圆灯"), "timing"),
        (x("等四秒再开窗灯"), x("每隔四秒开窗灯"), "repeat"),
        (x("关窗灯，延时三秒"), x("怎么关窗灯，延时三秒"), "other"),
    ]
    held = {x("请在十秒后开圆灯")}
    return pairs, held, dict(seed=54, steps=2, size=4)


def frozen(sem, room, tmp_path, *, pick=None, seed=54):
    pairs, held, cfg = inputs(sem, room)
    cfg["seed"] = seed
    net, chars = sem.fit(pairs, held=held, seconds=12, **cfg)
    if pick:
        with torch.no_grad():
            net.output.weight.zero_()
            net.output.bias.zero_()
            if pick != "tie":
                net.output.bias[sem.CLASSES.index(pick)] = 1
    pin = sem.design(pairs, **cfg)
    b = sem.serialize(net, pin=pin, chars=chars)
    path = tmp_path / f"review-{seed}.safetensors"
    path.write_bytes(b)
    return sem.Review(path, sem.sha(b), pin, chars), net


@pytest.mark.parametrize("error", ["held", "duplicate", "label", "missing", "size", "bad_token"])
def test_training_separates_held_and_normalized_pairs(sem, api, source, error):
    room = api._room(source)
    pairs, held, cfg = inputs(sem, room)
    if error == "held":
        held.add(sem.encode(room, "22秒后开圆灯！"))
    if error == "duplicate":
        pairs.append(pairs[0])
    if error == "label":
        pairs[0] = (*pairs[0][:2], "once")
    if error == "missing":
        pairs.pop()
    if error == "size":
        cfg["size"] = 3
    if error == "bad_token":
        pairs[0] = ((True, 2), *pairs[0][1:])
    with pytest.raises(ValueError):
        sem.fit(pairs, held=held, seconds=7, **cfg)


def test_no_swapped_vocabulary_design_or_checkpoint(sem, api, source, tmp_path):
    room = api._room(source)
    review, net = frozen(sem, room, tmp_path)
    rows = [sem.encode(room, "十秒后打开窗灯")]
    assert review.load().predict(rows) == net.predict(rows)
    for bad in [
        replace(review, chars=review.chars[:-1]),
        replace(review, pin="f" * 64),
        replace(review, digest="a" * 64),
    ]:
        with pytest.raises(ValueError):
            bad.load()
    review.path.write_bytes(review.path.read_bytes() + b"!")
    with pytest.raises(ValueError, match="checkpoint_mismatch"):
        review.load()


@pytest.mark.parametrize("pick", ["once", "timing", "repeat", "attribute", "other", "tie"])
@pytest.mark.parametrize("positive", [True, False])
def test_only_veto_no_second_model_pass(sem, api, source, tmp_path, pick, positive):
    review, _ = frozen(sem, api._room(source), tmp_path, pick=pick)
    call, events, head = setup_replay(
        api, tmp_path, source, positive=positive, builder=partial(sem.build, review=review)
    )
    receipts = [call(t) for t in ("十秒后开窗灯，圆灯保持", "十秒后开甲号灯1，甲号灯10保持")]
    assert len(events) == 2 and not head._forward_pre_hooks
    assert receipts[0]["request_binding"] != receipts[1]["request_binding"]
    assert receipts[0]["proposals"] == receipts[1]["proposals"]
    for r in receipts:
        assert r["schema"] == sem.SCHEMA and r["scope_eligible"] is positive
        assert r["review"] == (("undecided" if pick == "tie" else pick) if positive else "not_applicable")
        assert (r["review_ms"] > 0) is positive
        assert len(r["source_binding"]) == 64 and r["request_binding"] != r["source_binding"]
        assert not any(r[k] for k in ("scheduled", "cloud", "executed"))
        for p in r["proposals"].values():
            if positive and pick == "once":
                assert p == dict(
                    route="delay",
                    steps=[dict(device="窗灯", operation="delay_on", seconds=10)],
                    preserve=["圆灯"],
                )
            else:
                assert p == dict(route="decline", steps=[], preserve=[])
