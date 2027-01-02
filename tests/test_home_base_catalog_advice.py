"""Offline catalog advice cannot promote a preview to a scheduler or a write."""

import io
import json
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import Mock

import pytest

from ldm.mentor import native_power

KIT = "e" * 64


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_catalog_advice as api

    path = tmp_path / "catalog.json"
    path.write_bytes(
        api.encoded(
            dict(
                room="试验室",
                registered_rooms=["试验室", "厨房"],
                registered_scenes=["休息"],
                snapshot={
                    "devices": [
                        dict(label="色温灯1", display_name="台灯", product_type=3, state={}),
                        dict(label="壁灯", product_type=3, state={}),
                        dict(label="门口开关", product_type=13, state={"channel_power": {"1": None}}),
                    ]
                },
            )
        )
    )
    return api, path, api.sha(path.read_bytes())


def _plan(route, operation=None, **extra):
    return dict(
        schema="home.turn.experiment.v1",
        mode="advice",
        executed=False,
        inference_ms=11,
        request_binding="c" * 64,
        route=route,
        steps=[dict(device="台灯", operation=operation)] if operation else [],
        preserve=[],
        **extra,
    )


def _delay(request, answer):
    return dict(
        schema="home.offline.room-delay-handoff.v1",
        room_binding=answer["binding"],
        mode="advice",
        scheduled=False,
        executed=False,
        cloud=False,
        proposal=dict(
            route="delay", preserve=["壁灯"], steps=[dict(device="台灯", operation="delay_on", seconds=13)]
        ),
    )


def _unused(*_):
    raise AssertionError("unexpected extra inference or handoff")


def _run(site, text, plan, *, follow=_unused, signal="neutral"):
    api, path, pin = site

    def propose(source, record):
        assert record["text"] == text and source["room"] == "试验室"
        return plan, 1, 0

    def assess(room, sentence):
        assert sentence == text and room.name == "试验室"
        return signal

    view = api._preview(path, pin, KIT, propose, assess, follow)
    return view(text)


def test_same_engine_is_used_for_both_reviews(site, monkeypatch):
    api, path, pin = site
    opened = []

    @dataclass(frozen=True)
    class Parent:
        factory: object
        adapter: Path

        def start(self, digest):
            opened.append(digest)
            return self.factory(_unused, "head")

    def run(self, key):
        assert key == KIT
        return self.parent.start("parent")

    monkeypatch.setattr(api.scene.Trial, "start", run)
    reviews = Mock()
    reviews.bind.return_value = _delay
    reviews.assess.return_value = "neutral"
    monkeypatch.setattr(api, "load", Mock(return_value=reviews))
    factory = Mock(return_value=lambda *_: (_plan("mentor"), 1, 0))
    trial = api.scene.Trial(Parent(factory, path.parent), None, None, KIT)
    fn = api.start(
        trial, kit=KIT, catalog=path, catalog_pin=pin, directory=path.parent, manifest_pin="5" * 64
    )
    assert opened == ["parent"]
    factory.assert_called_once_with(_unused, "head")
    reviews.bind.assert_called_once_with(path, KIT, _unused, "head")
    req = dict(
        schema=native_power.SCHEMA,
        request_id="a" * 32,
        synthetic_preview=True,
        text="等十三秒再开色温灯1，壁灯保留",
    )
    sink = io.BytesIO()
    api.ui.serve(
        io.BytesIO(api.encoded(req) + b"\n" + api.encoded(dict(req, execute=True)) + b"\n"), sink, fn
    )
    good, bad = map(json.loads, sink.getvalue().splitlines())
    assert good["binding"] == native_power._binding(req)
    assert "13 秒后打开台灯，壁灯保持不变" in good["message"]
    assert "未开始计时" in good["message"] and "未创建预约" in good["message"]
    assert all(good[k] is False for k in ("executed", "cloud", "scheduled"))
    assert bad == {"error": "unavailable"}


def test_ordinary_power_and_unresolved_mentor(site):
    assert "计划打开台灯" in _run(site, "开台灯", _plan("write", "on"))
    assert "未转交" in _run(site, "以后再开台灯", _plan("mentor"), follow=lambda *_: None)


@pytest.mark.parametrize("text", ["台灯开13秒", "让台灯亮半小时", "台灯开三分钟再关", "开台灯１５秒"])
def test_duration_cannot_be_rendered_as_immediate(site, text):
    s = _run(site, text, _plan("write", "on"))
    assert "时间要求" in s and "计划打开台灯" not in s and "未创建预约" in s


def test_duration_in_name_does_not_count(site):
    api, _, _ = site
    devices = (api.home.Device("十秒灯", "lamp"),)
    assert not api._has_duration("打开十秒灯", devices)
    assert api._has_duration("打开十秒灯 3 秒", devices)


@pytest.mark.parametrize(
    "fault",
    [
        "scheduled",
        "executed",
        "cloud",
        "schema",
        "room_binding",
        "mode",
        "request",
        "wrong_lamp",
        "contact",
        "changed",
    ],
)
def test_reject_mismatched_reviews(site, fault):
    def follow(request, answer):
        result = _delay(request, answer)
        if fault == "request":
            request["text"] = "另一句"
        elif fault == "wrong_lamp":
            result["proposal"]["steps"][0]["device"] = "天灯"
        elif fault == "contact":
            result["proposal"]["preserve"] = ["门口开关"]
        elif fault == "changed":
            site[1].write_bytes(b"{}")
        else:
            result[fault] = True
        return result

    with pytest.raises(ValueError):
        _run(site, "过十三秒开台灯", _plan("mentor"), follow=follow)


@pytest.mark.parametrize(
    "route,operation",
    [("stop", None), ("mentor", None), ("read", "status"), ("write", "on")],
)
def test_location_cannot_create_or_retarget_a_step(site, route, operation):
    result = _run(site, "另一间的台灯", _plan(route, operation), signal="elsewhere")
    assert "请确认目标房间" in result
    assert "计划查询" not in result and "计划打开" not in result
    assert "未操作设备" in result


def test_held_duration_does_not_turn_into_delayed_start(site):
    result = _run(site, "开台灯十三秒再关", _plan("mentor"), signal="lasting")
    assert "时间要求" in result and "13 秒后打开" not in result


def test_undecided_or_broken_review_never_promotes_action(site):
    for route, op in (("read", "status"), ("write", "off")):
        result = _run(site, "台灯", _plan(route, op), signal="uncertain")
        assert "未能核实" in result
        with pytest.raises(ValueError, match="invalid_constraint_review"):
            _run(site, "台灯", _plan(route, op), signal="malformed")


def test_room_conflict_and_explicit_prior_reason(site):
    assert "请确认目标房间" in _run(site, "厨房的台灯", _plan("stop", abstained="room_conflict"))
    assert "执行一次还是重复" in _run(site, "台灯", _plan("stop", abstained="single_delay_unconfirmed"))


@pytest.mark.parametrize("signal", ["hold", "discussion"])
@pytest.mark.parametrize(
    "route,operation", [("mentor", None), ("write", "on"), ("write", "off"), ("stop", None)]
)
def test_nonaction_blocks_a_contrary_step_or_timer(site, signal, route, operation):
    preview = _run(site, "先别开台灯", _plan(route, operation), signal=signal)
    assert "未生成设备操作计划" in preview and "未更改已有预约" in preview
    assert "计划打开" not in preview and "计划关闭" not in preview


def _trained(api, path, pin):
    import torch

    c = api.constraints
    lamp = api.ui.catalog_room(path, pin)
    rows = [(c.spans.encode(lamp, t), i) for i, t in enumerate(("开台灯", "去旁边开台灯", "开台灯十分钟"))]
    held = [c.spans.encode(lamp, "别动台灯")]
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        data, entry = c.fit(rows, held=held, seed=23, steps=3, size=2, seconds=10)
        negatives = [
            (c.spans.encode(lamp, t), i) for i, t in enumerate(("开台灯", "先别开台灯", "教我怎么开台灯"))
        ]
        data2, entry2 = c.fit(negatives, held=held, seed=41, steps=3, size=2, seconds=10, version=c.NONACTION)
        with pytest.raises(ValueError, match="duplicate_or_held"):
            c.fit(rows, held=[rows[0][0]], seed=23, steps=3, size=2, seconds=10)
    finally:
        torch.set_num_threads(before)
    weights = path.parent / "constraints.safetensors"
    weights.write_bytes(data)
    assess = c.load(weights, entry)
    assert assess(lamp, "台灯") in (*c.LABELS, "uncertain")
    with pytest.raises(ValueError, match="mismatched_purpose_receipt"):
        c.panel.restore(c.panel.Checkpoint(weights, entry[0], entry[1], tuple(entry[2])))
    purpose = path.parent / "purpose.safetensors"
    purpose.write_bytes(data2)
    with pytest.raises(ValueError, match="mismatched_constraint_receipt"):
        c.load(purpose, entry2)
    with pytest.raises(ValueError, match="invalid_constraint_version"):
        c.load(purpose, entry2, version="third_party")
    return entry, entry2


def test_pin_both_the_training_parent_and_the_current_adapter(site):
    api, path, pin = site
    root = path.parent
    for name in api.CORE:
        (root / name).write_bytes(name.encode())
    constraints, purpose = _trained(api, path, pin)
    meta = dict(
        version=api.VERSION,
        core=api._core(root),
        constraints=constraints,
        purpose=purpose,
        parent="a" * 64,
        training="b" * 64,
        scope="c" * 64,
        reviews=[["d" * 64, "e" * 64, ["甲"]], ["f" * 64, "1" * 64, ["乙"]]],
    )
    raw = api.encoded(meta)
    (root / "manifest.json").write_bytes(raw)
    digest = api.sha(raw)
    reviews = api.load(root, digest, root, pin)
    assert reviews.source.parent == meta["parent"] and reviews.source.catalog_pin == pin
    with pytest.raises(ValueError, match="wrong_delay_manifest"):
        api.load(root, "2" * 64, root, pin)
    (root / api.CORE[-1]).write_bytes(b"other")
    with pytest.raises(ValueError, match="incompatible_delay_manifest"):
        api.load(root, digest, root, pin)
