"""Whole-plan agreement for an offline two-lamp catalog trial."""

from copy import deepcopy
from dataclasses import dataclass
from unittest.mock import Mock

import home_base_pair_advice as api
import pytest
from test_home_base_catalog_advice import KIT, _plan, _unused
from test_home_base_catalog_advice import site as site  # noqa: F401


def _preview(site, text, plan, signal):
    old, path, digest = site
    original = deepcopy(plan)
    paired = Mock(return_value=(plan, 1, 0))
    assess = Mock(return_value=signal)
    selected = api._select(_unused, paired, assess, KIT)
    follow = Mock(return_value=None)
    show = old._preview(path, digest, KIT, selected, lambda *_: "neutral", follow)
    result = show(text)
    assert follow.call_count == int(plan["route"] == "mentor")
    if plan["route"] == "mentor":
        assert follow.call_args.args[1]["plan"] == original
        assert "未转交" in result
    assert plan == original
    paired.assert_called_once()
    assert assess.call_count == int(plan["route"] == "write")
    assert "未操作设备，未创建预约" in result
    return result


@pytest.mark.parametrize("first", (True, False))
@pytest.mark.parametrize("name", ("台灯", "色温灯1"))
@pytest.mark.parametrize("signal", ("keep_first", "keep_second", "both", "uncertain"))
def test_extent_tracks_mention_not_catalog_order(site, first, name, signal):
    text = f"别动壁灯，打开{name}" if first else f"打开{name}，壁灯不动"
    plan = _plan("write", "on")
    plan["steps"][0]["device"] = name
    plan["preserve"] = ["壁灯"]
    rendered = _preview(site, text, plan, signal)
    match = signal == ("keep_first" if first else "keep_second")
    assert ("计划打开台灯" in rendered) == match
    assert ("壁灯保持不变" in rendered) == match


@pytest.mark.parametrize("signal", ("keep_first", "keep_second", "both", "uncertain"))
def test_cannot_edit_requested_group_into_a_partial_command(site, signal):
    plan = _plan("write", "off")
    plan["steps"].append(dict(device="壁灯", operation="off"))
    result = _preview(site, "先别开台灯，关闭壁灯", plan, signal)
    assert ("计划" in result.splitlines()[2] and "关闭" in result.splitlines()[2]) == (signal == "both")


@pytest.mark.parametrize("route", ("stop", "mentor"))
def test_no_retry_when_child_withholds(site, route):
    assert "计划打开" not in _preview(site, "开台灯，壁灯别动", _plan(route), "unknown")


@pytest.mark.parametrize(
    "text", ("打开台灯", "运行休息", "开台灯再关台灯", "台灯调到55%，关闭壁灯", "开台灯和门口开关")
)
def test_ineligible_schema_retains_original_path(site, text):
    _, path, digest = site
    doc = api.advice.room.catalog(path, digest)
    record, _ = api.advice.room._view(doc, text, api.advice.room._registered_names(doc))
    parent = Mock(return_value=(_plan("stop"), 1, 0))
    assert api._select(parent, _unused, _unused, KIT)(doc, record) == parent.return_value
    parent.assert_called_once_with(doc, record)


def test_unknown_vote_is_not_neutral(site):
    with pytest.raises(ValueError, match="unknown_extent_review"):
        _preview(site, "开台灯，壁灯不动", _plan("write", "on"), "neutral")


def test_guard_and_child_loaded_before_one_shared_engine(site, monkeypatch):
    old, path, digest = site
    head, score, adapter = object(), object(), object()
    guard = Mock(return_value="keep_second")
    follow = Mock(side_effect=AssertionError)
    open_review = Mock()
    open_review.bind.return_value = follow
    open_review.assess.return_value = "neutral"
    inspected = Mock()
    ordinary = Mock(return_value=(_plan("stop"), 1, 0))

    @dataclass(frozen=True)
    class Parent:
        factory: object
        adapter: object
        lamp_candidate: object
        candidate: object
        review: object

        def start(self, key):
            self.factory(score, head)
            return ordinary

    child = Mock(digest="1" * 64)
    child.bind.return_value = Mock()
    parent = Parent(inspected, adapter, Mock(), Mock(), Mock())
    parent.candidate.keys.base = "2" * 64
    trial = old.scene.Trial(parent, None, None, KIT)
    monkeypatch.setattr(old.scene.selection, "start", lambda p, k: (p.start(k), score))
    monkeypatch.setattr(old, "load", Mock(return_value=open_review))
    monkeypatch.setattr(api.pair, "load", Mock(return_value=child))
    monkeypatch.setattr(api.constraints, "load", Mock(return_value=guard))
    plan = _plan("write", "on")
    plan["preserve"] = ["壁灯"]
    paired = Mock(return_value=(plan, 1, 0))
    monkeypatch.setattr(api.registered, "_planner", Mock(return_value=paired))
    show = api.start(
        trial,
        kit=KIT,
        catalog=path,
        catalog_pin=digest,
        directory=path.parent,
        manifest_pin="4" * 64,
        weights=path.parent,
        weights_pin=child.digest,
        contract="5" * 64,
        guard=path,
        entry=["6" * 64, "7" * 64, []],
    )
    assert "计划打开台灯" in show("打开台灯，别动壁灯")
    assert "计划打开" not in show("打开台灯")
    inspected.assert_called_once_with(score, head)
    child.bind.assert_called_once_with(base_digest=parent.candidate.keys.base, head=head, score=score)
    assert open_review.bind.call_args.args[2:] == (score, head)
    assert paired.call_count == ordinary.call_count == guard.call_count == 1
    follow.assert_not_called()


@pytest.mark.parametrize("defect", ("other", "repeat", "wrong_field", "no_keep", "swapped"))
def test_coverage_checked_even_with_matching_vote(site, defect):
    old, path, digest = site
    room = old.ui.catalog_room(path, digest)
    text = "打开台灯，别动壁灯"
    frame = api.pair.plans.frames.identify(room, text)
    plan = _plan("write", "on")
    plan["preserve"] = ["壁灯"]
    if defect == "other":
        plan["steps"][0]["device"] = "门口开关"
    elif defect == "repeat":
        plan["steps"].append(dict(plan["steps"][0]))
    elif defect == "wrong_field":
        plan["steps"][0].update(operation="brightness", value=50)
    elif defect == "no_keep":
        plan["preserve"] = []
    elif defect == "swapped":
        plan["steps"][0]["device"] = "壁灯"
        plan["preserve"] = ["台灯"]
    prior = deepcopy(plan)
    if defect == "repeat":
        with pytest.raises(ValueError, match="repeated_target"):
            api._review(room, text, frame, plan, _unused, KIT)
        assert plan == prior
        return
    result = api._review(room, text, frame, plan, lambda *_: "keep_second", KIT)
    assert plan == prior and result["request_binding"] != plan["request_binding"]
    assert result["route"] == "stop" and result["abstained"] == "paired_extent_unverified"
    assert not result["steps"] and not result["preserve"]
    with pytest.raises(ValueError, match="wrong_paired_frame"):
        api._review(room, "壁灯打开，台灯别动", frame, plan, _unused, KIT)


def test_extent_cannot_use_the_purpose_checkpoint(site, tmp_path):
    from test_home_base_catalog_advice import _trained

    old, path, digest = site
    _, entry = _trained(old, path, digest)
    with pytest.raises(ValueError, match="mismatched_constraint_receipt"):
        api.constraints.load(tmp_path / "purpose.safetensors", entry, version=api.constraints.PAIR)
