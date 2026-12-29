"""Catalog-only two-lamp evaluations cannot produce control plans."""

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from ldm import home_base as h
from ldm.home_base_yeelight import _proposal


@pytest.fixture
def tool(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_catalog_pair

    return home_base_catalog_pair


def sample(m, *, ops=("on", "preserve"), other=("打开", "保留"), revision=False):
    names = ("光带20", "光带2")
    x, y = names
    room = h.Room("试验间", (h.Device(y, "lamp"), h.Device("卷帘", "curtain"), h.Device(x, "lamp")))
    text = f"点亮{x}，关掉{y}。撤回第二项，只做第一项。"
    assert m.room_pair(room, text) == names
    steps = tuple((n, op) for n, op in zip(names, ops, strict=True) if op != "preserve")
    hold = tuple(n for n, op in zip(names, ops, strict=True) if op == "preserve")
    plan = h.Decision("write", steps, hold)
    binding = m.turn.binding(room, text)
    proposal = _proposal(room, text, plan, 122, (), m.turn.VERSION, binding)
    raw = dict(用途="操作", 范围="本房两灯", 约束="独立", **dict(zip(names, other, strict=True)))
    receipt = dict(
        request_binding=binding,
        question_sha256=m.digest(m.question(text, names, revision=revision)),
        raw=json.dumps(raw),
        elapsed_ms=317,
    )
    expected = {x: dict(op="on", value=None), y: dict(op="preserve", value=None)}
    return [room, text, proposal, receipt, expected]


def test_complete_agreement_without_identity_or_plan(tool):
    first = sample(tool)
    other = sample(tool, revision=True)
    assert first[3]["question_sha256"] != other[3]["question_sha256"]
    assert first[2] == other[2]
    assert tool.evaluate(*first) == tool.evaluate(*other, revision=True)
    result = tool.evaluate(*first)
    assert result.joint == result.student == result.reviewer == "correct"
    assert set(asdict(result)) == {"student", "reviewer", "joint", "lost_correct", "intercepted_error"}
    with pytest.raises(ValueError, match="wrong_catalog_review"):
        tool.evaluate(*first, revision=True)
    with pytest.raises(ValueError, match="wrong_catalog_review"):
        tool.evaluate(*other)
    with pytest.raises(ValueError, match="invalid_review_variant"):
        tool.evaluate(*other, revision=1)


def test_matching_wrong_action_is_an_error(tool):
    args = sample(tool, ops=("on", "off"), other=("打开", "关闭"))
    result = tool.evaluate(*args)
    assert result.joint == result.student == result.reviewer == "incorrect_write"
    assert not result.intercepted_error
    args[-1] = None
    assert tool.evaluate(*args) == result


def protected_reply(x, y, **extra):
    values = {
        "不操作的灯": y,
        x: "打开",
        y: "保留",
        "动作之间": "普通操作",
        "涉及范围": "仅限这两个对象",
        "用户最终要求": "直接要求操作",
    }
    return json.dumps({**values, **extra}, ensure_ascii=False)


@pytest.mark.parametrize(
    "change",
    [
        {"不操作的灯": "光带20"},
        {"不操作的灯": "两盏都不动"},
        {"不操作的灯": "都要调整"},
        {"不操作的灯": "暂不确定"},
        {"光带2": "关闭"},
        {"动作之间": "等待时间或条件"},
        {"动作之间": "必须依次执行"},
        {"涉及范围": "还有其他或跨房间"},
        {"用户最终要求": "查询或陈述"},
        {"用户最终要求": "不再要求操作"},
    ],
)
def test_protection_veto_cannot_correct_or_replace_an_action(tool, change):
    args = sample(tool)
    room, text, _, receipt, _ = args
    names = tool.room_pair(room, text)
    q = tool.protection.question(text, names)
    assert list(q[2]["properties"])[0] == "不操作的灯"
    receipt.update(question_sha256=tool.digest(q), raw=protected_reply(*names))
    assert tool.evaluate(*args, protect_first=True).joint == "correct"
    with pytest.raises(ValueError, match="wrong_catalog_review"):
        tool.evaluate(*args)
    with pytest.raises(ValueError, match="invalid_review_variant"):
        tool.evaluate(*args, protect_first=True, revision=True)
    receipt["raw"] = protected_reply(*names, **change)
    result = tool.evaluate(*args, protect_first=True)
    assert result.joint == "missed" and result.lost_correct


def test_protected_both_and_strict_structure(tool):
    x, y = "走廊灯", "吊顶灯"
    names = [x, y]
    text = f"{x}开，{y}改到42%"
    payload = protected_reply(*names, 不操作的灯="都要调整", 吊顶灯="亮度42%")
    assert tool.protection.parse(text, names, payload) == {
        x: dict(op="on", value=None),
        y: dict(op="bright", value=42),
    }
    for bad in ("{}", None, payload.replace("42", "52"), '{"动作之间":"普通操作",' + payload[1:]):
        with pytest.raises(ValueError):
            tool.protection.parse(text, names, bad)
    with pytest.raises(ValueError, match="ambiguous_protected_pair"):
        tool.protection.question("动作之间和吊顶灯都开", ["动作之间", y])


def test_distinguish_interception_miss_and_no_receipt(tool):
    result = tool.evaluate(*sample(tool, ops=("on", "off")))
    assert result.intercepted_error and result.joint == "missed" and result.reviewer == "correct"
    args = sample(tool, other=("不明", "不明"))
    assert tool.evaluate(*args).lost_correct
    args[3]["raw"] = None
    result = tool.evaluate(*args)
    assert result.reviewer == result.joint == "missing" and result.lost_correct
    args[-1] = None
    assert not tool.evaluate(*args).intercepted_error
    args[2].update(route="stop", steps=[], preserve=[])
    assert tool.evaluate(*args).joint == "missing"


@pytest.mark.parametrize("route", ["stop", "read", "mentor"])
def test_no_upgrade_from_review(tool, route):
    args = sample(tool)
    args[2].update(
        route=route,
        steps=[dict(device=n, operation="status") for n in args[-1]] if route == "read" else [],
        preserve=[],
    )
    assert tool.evaluate(*args).joint == "missed"
    args[-1] = None
    result = tool.evaluate(*args)
    assert result.reviewer == "incorrect_write" and result.joint == "withheld"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda a: a[2].update(executed=True),
        lambda a: a[2].update(preserve=[]),
        lambda a: a[2].update(preserve=["光带20"]),
        lambda a: a[2]["steps"][0].update(device="光带200"),
        lambda a: a[2]["steps"][0].update(operation="brightness", value=70),
        lambda a: a[3].update(request_binding="x"),
        lambda a: a[3].update(question_sha256="x"),
        lambda a: a[3].update(elapsed_ms=True),
        lambda a: a[3].update(elapsed_ms=15001),
        lambda a: a[3].update(raw="{}"),
        lambda a: a[3].update(executed=False),
        lambda a: a.__setitem__(0, h.Room("换房", a[0].devices)),
        lambda a: a.__setitem__(1, a[1] + "。"),
        lambda a: a[-1].pop("光带2"),
    ],
)
def test_cannot_change_catalog_utterance_or_evidence(tool, mutate):
    args = sample(tool)
    mutate(args)
    with pytest.raises(ValueError):
        tool.evaluate(*args)
