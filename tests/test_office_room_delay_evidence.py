"""The synthetic timer lab must reject mismatches before starting any cron jobs."""

import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from office_room_delay_capture import observe
from office_room_delay_evidence import Trial, _pinned, validate_jobs, verified

from ldm.mentor.nine_wire import LAMPS
from ldm.mentor.privacy import Plan, Step
from ldm.mentor.room_delay import render

NOTE = "每次试用都从同一组模拟灯态开始。要控制实物，请在左侧选择「办公室设备助手」。"


def _preview(**overrides):
    delay = SimpleNamespace(render=render)
    plan = Plan((Step(target=LAMPS["筒灯"], action="delay_off", value=4),), frozenset([LAMPS["射灯"]]))

    def respond(req):
        body = delay.render(plan) if req["request_id"] == "a" * 32 else "未能核实完整方案，请补充或拆分要求。"
        return (
            dict(
                request_id=req["request_id"],
                synthetic_preview=True,
                executed=False,
                scheduled=False,
                cloud=False,
                message=f"**合成房间 · 仅预览**\n\n{body}\n\n本地 9B 基模 · 未操作设备，未创建预约。",
            )
            | overrides
        )

    return SimpleNamespace(synthetic_response=respond), delay


@pytest.fixture
def packet(tmp_path):
    op, rd = _preview()
    respond = op.synthetic_response
    target = tmp_path / "capture.json"
    expected = dict(target="筒灯", power=False, wait=4, preserve=["射灯"])
    cases = [
        dict(text="射灯不变，4秒后关筒灯", expected=expected),
        dict(text="射灯别动，等四秒关筒灯", expected=expected.copy()),
        dict(text="4 秒内关筒灯", expected=None),
    ]
    messages = []
    with observe(op, rd, target):
        for k, case in zip("abc", cases, strict=True):
            req = dict(request_id=k * 32, text=case["text"])
            reply = op.synthetic_response(req)
            messages.append([reply["message"] + "\n\n" + NOTE, 5])
    assert rd.render is render and op.synthetic_response is respond
    data = _pinned(target, hashlib.sha256(target.read_bytes()).hexdigest())
    assert all(x["text"] not in target.read_text(encoding="utf8") for x in cases)
    return data, cases, messages


def test_read_plan_not_prose(packet):
    assert verified(*packet) == ([Trial("a" * 32, "筒灯", False, 4, ("射灯",))], 1)


@pytest.mark.parametrize(
    "body",
    [
        "没有得到完整、明确的操作计划。请说明要改哪些设备、哪些保持原样。",
        "本次未生成操作计划。当前只预览「办公室」里的设备。如需操作，请说明要改哪些设备、哪些保持原样。",
    ],
)
def test_scope_notice_stays_a_stop_even_with_a_matching_receipt(packet, body):
    captures, _, messages = packet
    original = messages[2][0]
    for suffix in ("", "已经提交。"):
        revised = original.replace("未能核实完整方案，请补充或拆分要求。", body + suffix)
        messages[2][0] = revised
        captures[2]["ui_sha256"] = hashlib.sha256(revised.rpartition("\n\n")[0].encode()).hexdigest()
        if suffix:
            with pytest.raises(ValueError):
                verified(*packet)
        else:
            assert verified(*packet) == ([Trial("a" * 32, "筒灯", False, 4, ("射灯",))], 1)


def test_expanded_timer_batch_stays_bounded(packet):
    trial = verified(*packet)[0][0]
    pin = "4" * 64
    jobs = [(replace(trial, key=f"{i:032x}", seconds=15), pin, "apply") for i in range(6)]
    validate_jobs(jobs)
    for changed in (
        [],
        jobs + [jobs[0]],
        jobs + [(trial, pin, "apply")],
        [(trial, pin, "unsupported")],
        [(trial, pin[1:], "apply")],
        [(replace(trial, key="x" * 32), pin, "apply")],
        [(replace(trial, seconds=31), pin, "apply")],
        [(replace(trial, name="outside"), pin, "apply")],
        [(replace(trial, key=f"{i:032x}"), pin, "apply") for i in range(17)],
    ):
        with pytest.raises(ValueError):
            validate_jobs(changed)


@pytest.mark.parametrize(
    "field",
    [
        "power",
        "wait",
        "target",
        "preserve",
        "scope",
        "text",
        "ui",
        "banner",
        "id",
        "order",
        "missing",
        "extra",
        "boolean",
        "bad_stop",
        "missing_proposal",
        "unexpected",
        "swap",
    ],
)
def test_reject_entire_batch(packet, field):
    rows, cases, messages = packet
    proposal = rows[0]["proposal"]
    if field in {"power", "wait", "target", "preserve"}:
        cases[0]["expected"][field] = {"power": True, "wait": 5, "target": "灯带2", "preserve": []}[field]
    elif field == "text":
        cases[1]["text"] += "！"
    elif field == "scope":
        proposal["preserve"] = []
    elif field == "ui":
        messages[0][0] = messages[0][0].replace("筒灯", "灯带2")
    elif field == "banner":
        messages[0][0] += "!"
    elif field == "id":
        rows[1]["id"] = rows[0]["id"]
    elif field == "order":
        rows[1]["i"] = True
    elif field == "missing":
        messages.pop()
    elif field == "extra":
        proposal["steps"][0]["branch"] = "x"
    elif field == "boolean":
        proposal["steps"][0]["value"] = True
        cases[0]["expected"]["wait"] = 1
    elif field == "bad_stop":
        cases[1]["expected"]["wait"] = True
    elif field == "missing_proposal":
        rows[0]["proposal"] = None
    elif field == "unexpected":
        cases[0]["expected"] = None
    elif field == "swap":
        rows[0], rows[1] = rows[1], rows[0]
    with pytest.raises(ValueError):
        verified(*packet)


@pytest.mark.parametrize(
    "bad",
    [
        dict(scheduled=True),
        dict(executed=0),
        dict(cloud=True),
        dict(synthetic_preview=False),
        dict(request_id="b" * 32),
    ],
)
def test_invalid_worker_receipt_leaves_no_capture(tmp_path, bad):
    op, rd = _preview(**bad)
    dest = tmp_path / "output"
    with pytest.raises(ValueError, match="not_a_synthetic_preview"), observe(op, rd, dest):
        op.synthetic_response(dict(request_id="a" * 32, text="测试"))
    assert not dest.exists() and rd.render is render


def test_no_repeat_or_overwrite(tmp_path):
    op, rd = _preview()
    dest = tmp_path / "output"
    req = dict(request_id="a" * 32, text="测试")
    with pytest.raises(ValueError, match="unexpected_request_order"), observe(op, rd, dest):
        op.synthetic_response(req)
        op.synthetic_response(req)
    assert not dest.exists()
    dest.write_text("[]", encoding="utf8")
    with pytest.raises(FileExistsError), observe(op, rd, dest):
        op.synthetic_response(req)
    with pytest.raises(ValueError):
        _pinned(dest, "0" * 64)
    assert json.loads(dest.read_bytes()) == []
