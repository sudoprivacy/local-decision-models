"""Check the isolated correction worker on synthetic messages and a disposable stream."""

import io
import json
import runpy
import subprocess
import sys
import zipfile
from copy import deepcopy
from pathlib import Path

import pytest

from ldm.mentor import (
    keep_correction as worker,
)
from ldm.mentor import (
    keep_review,
    native_power,
    nine_wire,
    pair_coverage,
    pair_instruction,
    power_review,
)
from ldm.mentor import (
    pair_correction as check,
)

TEXT = "请把灯带1打开，说错了，要关灯带1，筒灯照旧"
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def packet():
    room = nine_wire.synthetic_room(TEXT)
    return dict(
        schema=keep_review.SCHEMA,
        text=TEXT,
        request_id="b" * 32,
        observed_at=room["observed_at"],
        lamps={
            d["display_name"]: [
                d["state"][key] for key in ("power", "brightness_percent", "color_temperature_kelvin")
            ]
            for d in room["devices"]
        },
    )


def fake(monkeypatch, *, changes=None):
    overrides = changes or {}
    log = []

    def answer(prompt, source, schema, limit):
        content = json.loads(source)
        assert content["原话"] == TEXT and set(content) <= {"登记灯具", "登记设备名", "原话"}
        if prompt == check._EDIT:
            key = "edit"
            data = {
                "性质": "明确更正",
                "依据": "说错了",
                "涉及设备": ["灯带1", "筒灯"],
                "改口对象": "灯带1",
                "废止": "开",
                "最后": "关",
                "不动": "筒灯",
            }
        elif prompt == check._SCOPE:
            key = "inventory"
            data = {"全部设备": ["筒灯", "灯带1"], "附加要求": "无"}
        elif prompt == check._FACT:
            key = "timing"
            data = {"约定时机": "否", "多次变化": "否", "附加事项": "否"}
        elif prompt == power_review.SCOPE_REVIEW:
            key = "place"
            data = {"地点": "默认"}
        elif prompt.startswith(power_review.POWER_REVIEW):
            assert prompt.count(worker._POWER) == 1
            key = "blind"
            data = {"涉及设备": ["灯带1", "筒灯"], "请求类型": "立即单灯开关", "决定": "立即关闭灯带1"}
        else:
            assert prompt == pair_coverage.PROMPT + worker._SCOPE
            key = "scope"
            data = {"类别": "保留"}
        log.append(key)
        assert set(data) == set(schema["required"])
        return json.dumps(data | overrides.get(key, {}))

    def paired(text, *, complete):
        assert text == TEXT
        log.append("pair")
        if pair_coverage.classify(text, complete) != pair_coverage.KEEP:
            return {"source": "independent_pair", "reason": "incomplete"}
        goals = {"灯带1": dict(op="off", value=None), "筒灯": dict(op="preserve", value=None)}
        return {"source": "independent_pair", "goals": goals | overrides.get("roles", {})}

    monkeypatch.setattr(pair_instruction, "evaluate_complete", paired)
    return answer, log


def test_corrected_request_keeps_original_binding(monkeypatch):
    answer, log = fake(monkeypatch)
    query = packet()
    before = deepcopy(query)
    reply = worker.evaluate(query, complete=answer)
    assert before == query
    assert reply["executed"] is reply["pair"]["executed"] is False
    assert keep_review.checked(query, reply) == ("灯带1", False, "筒灯")
    assert sorted(log) == sorted(["edit", "inventory", "timing", "pair", "place", "scope", "blind"])
    with pytest.raises(ValueError):
        keep_review.checked(dict(query, text=TEXT + "。"), reply)


@pytest.mark.parametrize(
    "changes",
    [
        {"edit": {"依据": "根本没说"}},
        {"edit": {"最后": "开"}},
        {"edit": {"改口对象": "筒灯", "不动": "灯带1"}},
        {"inventory": {"全部设备": ["灯带1", "筒灯", "空调"]}},
        {"inventory": {"附加要求": "有"}},
        {"timing": {"约定时机": "是"}},
        {"timing": {"多次变化": "是"}},
        {"timing": {"附加事项": "是"}},
        {"place": {"地点": "待核实"}},
        {"blind": {"决定": "立即开启灯带1"}},
        {"blind": {"决定": "立即关闭筒灯"}},
        {"blind": {"请求类型": "多项操作"}},
        {"scope": {"类别": "开关"}},
        {"roles": {"筒灯": dict(op="on", value=None)}},
    ],
)
def test_no_reconsideration_after_any_veto(monkeypatch, changes):
    answer, log = fake(monkeypatch, changes=changes)
    monkeypatch.setattr(native_power, "pair_opinion", lambda *_: pytest.fail("retried"))
    query = packet()
    reply = worker.evaluate(query, complete=answer)
    assert keep_review.checked(query, reply) is None
    assert log.count("pair") == 1 and log.count("blind") <= 1


def test_non_correction_uses_unmodified_review_once(monkeypatch):
    answer, log = fake(monkeypatch, changes={"edit": {"性质": "普通或不明", "依据": ""}})

    def ordinary(request):
        log.append("ordinary")
        return native_power._pair_opinion(request, lambda _: dict(source="independent_pair", reason="order"))

    monkeypatch.setattr(native_power, "pair_opinion", ordinary)
    monkeypatch.setattr(native_power, "_blind", lambda text: None)
    query = packet()
    assert keep_review.checked(query, worker.evaluate(query, complete=answer)) is None
    assert log == ["edit", "ordinary"]


def test_malformed_changed_and_stale_inputs(monkeypatch):
    query = packet()
    answer, _ = fake(monkeypatch)
    with pytest.raises(ValueError):
        worker.evaluate(dict(query, observed_at="2001-01-01T00:00:00Z"), complete=lambda *_: pytest.fail())
    with pytest.raises(ValueError):
        worker.evaluate(query, complete=lambda *_: '{"性质":"明确更正","性质":"普通或不明"}')

    def mutate(*args):
        query["request_id"] = "a" * 32
        return answer(*args)

    with pytest.raises(ValueError, match="changed_review_request"):
        worker.evaluate(query, complete=mutate)


def test_worker_failure_never_falls_back(monkeypatch):
    def fail(data):
        raise ValueError("unavailable")

    monkeypatch.setattr(worker, "evaluate", fail)
    seen = io.BytesIO()
    worker.serve(io.BytesIO(json.dumps(packet()).encode() + b"\n"), seen)
    assert json.loads(seen.getvalue()) == {"error": "unavailable"}


def test_independent_build_and_entry(tmp_path):
    build = runpy.run_path(str(SCRIPTS / "build_mentor_native.py"))["build"]
    one, base = tmp_path / "one.pyz", tmp_path / "base.pyz"
    pin = build(one, correction_keep_review=True)
    assert pin == build(tmp_path / "two.pyz", correction_keep_review=True)
    assert pin != build(base, mention_keep_review=True)
    with pytest.raises(ValueError, match="multiple_studies"):
        build(tmp_path / "bad.pyz", correction_keep_review=True, office_preview=True)
    with zipfile.ZipFile(one) as new, zipfile.ZipFile(base) as original:
        assert "mentor/keep_correction.py" not in original.namelist()
        assert all(new.read(n) == original.read(n) for n in original.namelist() if n != "__main__.py")
    run = subprocess.run(
        [sys.executable, "-I", "-B", str(one)], input=b"{}\n", capture_output=True, check=True, timeout=12
    )
    assert json.loads(run.stdout) == {"error": "unavailable"}
