"""Synthetic room names. Verify the independent detector and original review chain."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ldm import home_base as home

ROOM = home.Room(
    "灯厅2",
    tuple(home.Device(n, "lamp") for n in ("东壁灯", "西壁灯", "圆灯", "长灯"))
    + (home.Device("散场", "scene"), home.Device("窗帘", "curtain")),
)
TEXT = "打开灯厅2里的所有灯"
SITE = ("灯厅2", "玻璃房")


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_room_address as api

    return api


def test_marks_only_the_current_address(api):
    plain, marked, span = api._address(ROOM, TEXT, SITE)
    assert span == (2, 5)
    assert plain.offsets == marked.offsets
    assert [i for i, s in enumerate(marked.symbols) if s != plain.symbols[i]] == [2, 3, 4]


@pytest.mark.parametrize(
    "text",
    [
        "打开所有灯",
        "打开灯厅21的灯",
        "灯厅2和玻璃房一起关灯",
        "灯厅2，灯厅2的灯全部打开",
        "灯厅2的灯都开，长灯不变",
        "关掉灯厅2所有壁灯",
        "运行灯厅2的散场",
        "关上灯厅2的窗帘",
        "等十秒再打开灯厅2所有灯",
    ],
)
def test_leave_other_cases_on_original_path(api, text):
    assert api._address(ROOM, text, SITE) is None


@pytest.mark.parametrize("site", [(), ("别处",), ("灯厅2", "灯厅2")])
def test_unregistered_or_duplicated_room(api, site):
    if len(site) > 1:
        with pytest.raises(ValueError, match="ambiguous"):
            api._address(ROOM, TEXT, site)
    else:
        assert api._address(ROOM, TEXT, site) is None


def test_do_not_reinterpret_single_or_pair_as_room(api):
    for count in (1, 2):
        assert api._address(home.Room(ROOM.name, ROOM.devices[:count]), TEXT, SITE) is None


def _result():
    return SimpleNamespace(
        receipt={
            "plan": dict(
                mode="advice",
                executed=False,
                route="write",
                steps=[dict(device=d.name, operation="on") for d in ROOM.devices if d.kind == "lamp"],
                preserve=[],
            )
        },
        timing=None,
        trace=dict(votes=[("all_on", []), ("room_now", [])]),
    )


@pytest.mark.parametrize(
    "fault", ["scope", "intent", "direction", "partial", "extra", "preserve", "time", "executed", "amount"]
)
def test_whole_means_every_lamp_in_one_direction(api, fault):
    result = _result()
    api._check(ROOM, TEXT, result)
    plan = result.receipt["plan"]
    if fault == "scope":
        result.trace["votes"][1] = ("hold", [])
    elif fault == "intent":
        result.trace["votes"][0] = ("pair", [])
    elif fault == "direction":
        plan["steps"][0]["operation"] = "off"
    elif fault == "partial":
        plan["steps"].pop()
    elif fault == "extra":
        plan["steps"].append(dict(device="窗帘", operation="fully_open"))
    elif fault == "preserve":
        plan["preserve"].append("窗帘")
    elif fault == "time":
        result.timing = {}
    elif fault == "executed":
        plan["executed"] = True
    text = TEXT + "调到40%" if fault == "amount" else TEXT
    with pytest.raises(ValueError):
        api._check(ROOM, text, result)


def test_context_cannot_leak_between_threads_or_after_failure(api):
    detector = api._BoundDetector()
    token = detector.current.set(SimpleNamespace(predict=lambda rows: ["current"]))
    try:
        assert detector.predict([]) == ["current"]
        with ThreadPoolExecutor(max_workers=1) as pool:
            with pytest.raises(ValueError, match="missing_room_turn"):
                pool.submit(detector.predict, []).result()
    finally:
        detector.current.reset(token)
    with pytest.raises(ValueError, match="missing_room_turn"):
        detector.predict([])


@pytest.mark.parametrize("outside,second", [(True, False), (False, True), (False, False)])
def test_unchanged_pipeline_single_score_and_cleanup(api, monkeypatch, tmp_path, outside, second):
    with torch.random.fork_rng(devices=[]):
        first = api.address.spans.Tagger(()).eval()
        other = api.address.spans.Tagger((api.address.rooms.MARKER,)).eval()
    record = dict(
        room=ROOM.name,
        registered_rooms=list(SITE),
        registered_scenes=["散场"],
        text=TEXT,
        snapshot={
            "devices": [
                dict(label=d.name, product_type=3 if d.kind == "lamp" else 6, state={})
                for d in ROOM.devices
                if d.kind != "scene"
            ]
        },
    )
    initial = deepcopy(record)
    (plain, marked, _) = api._address(ROOM, TEXT, SITE)
    calls = []

    def first_read(rows):
        if rows != [plain]:
            assert rows == [api.address.spans.encode(ROOM, "查一下长灯")]
            return [((0, 1),)]
        return [((2, 3), (6, 7)) if outside else ((2, 3),)]

    def second_read(rows):
        assert rows == [marked]
        calls.append("context")
        return [((0, 1),) if second else ()]

    monkeypatch.setattr(first, "predict", first_read)
    monkeypatch.setattr(other, "predict", second_read)
    monkeypatch.setattr(api.reviewed, "_read_manifest", lambda *a: dict(recipe="test"))
    monkeypatch.setattr(api.reviewed.named, "_restore", lambda *a: ("a" * 64, other))
    monkeypatch.setattr(api.reviewed, "_read", lambda *a: None)
    prepared = (None, None, None, dict(models=dict(heads=dict(omission=first))), None, None, None)
    captured = []

    def fake(directory, manifest, head, options):
        assert head is other
        reader = options[3]["models"]["heads"]["omission"]
        captured.append(reader)

        def factory(score):
            def review(doc):
                score(doc["text"])
                data = _result()
                if reader.predict([api.address.spans.encode(ROOM, doc["text"])])[0]:
                    data.receipt["plan"].update(route="stop", steps=[])
                return api.kit.Review(data.receipt, "e" * 64, data.trace, data.timing)

            return review

        return "b" * 64, factory

    monkeypatch.setattr(api.reviewed, "_individual", fake)
    key, build = api.experiment(tmp_path, "c" * 64, prepared)
    assert key != "c" * 64 and len(captured) == 2 and captured[0] is first
    result = build(calls.append)(record)
    assert calls == ([TEXT] if outside else [TEXT, "context"])
    assert result.receipt["plan"]["route"] == ("stop" if outside or second else "write")
    assert result.binding != "e" * 64 and record == initial
    assert prepared[3]["models"]["heads"]["omission"] is first

    def broken(_):
        raise RuntimeError("scoring")

    with pytest.raises(RuntimeError, match="scoring"):
        build(broken)(record)
    with pytest.raises(ValueError, match="missing_room_turn"):
        captured[1].predict([plain])
    fallback = build(lambda q: None)(dict(record, text="查一下长灯"))
    assert fallback.binding == "e" * 64
