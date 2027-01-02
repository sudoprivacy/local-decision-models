from dataclasses import replace

import home_base_matched_audit as audit
import pytest

from ldm import home_base as home

p = audit.plans
ROOM = home.Room("卧室", (home.Device("灯带", "lamp"), home.Device("筒灯", "lamp")))
KEYS = dict(source="a" * 64, contract="b" * 64, review_key="c" * 64)


def record(text, goal="stop", prior="stop", proposal="pair", roles=("on", "off"), now=True):
    frame = p.frames.identify(ROOM, text)
    return audit.Trial(
        ROOM,
        text,
        p.Example(frame, goal, ("on", "off")),
        p.Prediction(frame.binding, KEYS["source"], prior, roles),
        p.Prediction(frame.binding, KEYS["contract"], proposal, roles),
        p.Purpose(frame.binding, KEYS["review_key"], "direct", "now" if now else "wait"),
    )


def test_detect_new_errors_even_when_total_errors_drop():
    rows = (
        record("灯带开筒灯关，取消", prior="pair", proposal="stop"),
        record("他说灯带开筒灯关", prior="pair", proposal="stop"),
        record("转述灯带开筒灯关"),
        record("灯带开筒灯关", goal="write"),
    )
    result = audit.compare(rows, **KEYS)
    assert (result["previous_exact"], result["exact"]) == (1, 3)
    assert (result["gains"], result["losses"]) == (3, 1)
    assert result["removed_wrong_write"] == 2
    assert result["wrong_write"] == result["new_wrong_write"] == 1
    assert all(type(v) is int for v in result.values())


def test_isolate_bottleneck_without_patching_an_incomplete_plan():
    rows = (
        record("开灯带关筒灯", goal="write", roles=(None, "off")),
        record("灯带亮筒灯灭", goal="write", roles=("off", "on")),
        record("请开灯带关筒灯", goal="write", proposal="stop"),
        record("开启灯带关掉筒灯", goal="write", now=False),
        record("关掉灯带开启筒灯这句改写", proposal="read", roles=("status", "status")),
    )
    result = audit.compare(rows, **KEYS)
    assert result["exact"] == 0
    assert result["device_error"] == 2
    assert result["route_error"] == result["review_error"] == 1
    assert result["new_wrong_read"] == result["new_wrong_write"] == 1


def test_refuse_swapped_slots_labels_repeated_prompts_and_mixed_bindings():
    item = record("开灯带关筒灯")
    for rows in [
        (),
        (item, item),
        (replace(item, proposal=replace(item.proposal, roles=("off", "on"))),),
        (replace(item, review=replace(item.review, binding="d" * 64)),),
        (replace(item, text="开灯带关筒灯吧"),),
        (replace(item, prior=replace(item.prior, contract=KEYS["contract"])),),
        (replace(item, target=replace(item.target, goal="read")),),
    ]:
        with pytest.raises(ValueError):
            audit.compare(rows, **KEYS)
