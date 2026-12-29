"""The optional one-call shadow is never an authorizer or a fallback."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from ldm import home_base as h
from ldm.home_base_yeelight import _proposal
from ldm.mentor import native_power, nine_wire

TEXT = "把壁灯和吊灯都打开"
NAMES = ("吊灯", "壁灯")


@pytest.fixture
def v(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_pair_verdict

    return home_base_pair_verdict


def raw(**overrides):
    return json.dumps(
        dict(dict(用途="操作", 范围="本房两灯", 约束="独立", 壁灯="打开", 吊灯="打开"), **overrides),
        ensure_ascii=False,
    )


def test_unmodified_question_in_first_mention_order(v):
    prompt, source, schema, limit = v.question(TEXT, NAMES)
    assert json.loads(source) == {"本房灯名": ["壁灯", "吊灯"], "用户原话": TEXT}
    assert v.question(TEXT, NAMES[::-1]) == (prompt, source, schema, limit)
    assert list(schema["properties"]) == schema["required"] == ["用途", "范围", "约束", "壁灯", "吊灯"]
    assert schema["properties"]["壁灯"]["enum"] == ["打开", "关闭", "保留", "不明"]
    assert v.digest(v.question(TEXT, NAMES)) != v.digest(v.question(TEXT + "。", NAMES))
    assert v.parse(TEXT, NAMES, raw()) == {name: {"op": "on", "value": None} for name in NAMES}


@pytest.mark.parametrize("order", [("廊灯7", "廊灯70"), ("廊灯70", "廊灯7")])
@pytest.mark.parametrize("reverse", [False, True])
def test_numbered_pair_in_mention_order(v, order, reverse):
    x, y = order
    text = f"请开{x}，再说一次，{x}开着，{y}别动"
    names = order[::-1] if reverse else order
    room = h.Room("廊", tuple(h.Device(n, "lamp") for n in names))
    assert v.room_pair(room, text) == order
    _, source, schema, _ = v.question(text, names)
    assert json.loads(source) == {"本房灯名": list(order), "用户原话": text}
    assert schema["required"][-2:] == list(order)
    ans = json.dumps(dict(用途="操作", 范围="本房两灯", 约束="独立", **{x: "打开", y: "保留"}))
    assert v.parse(text, names, ans) == {
        x: dict(op="on", value=None),
        y: dict(op="preserve", value=None),
    }


@pytest.mark.parametrize(
    "text",
    [
        "只开廊灯70",
        "廊灯7和廊灯700开",
        "廊灯7０和廊灯70开",
        "廊灯7、廊灯70和廊灯700开",
        "廊灯7、廊灯70和廊灯8开",
        "廊灯70和廊灯70都开",
    ],
)
def test_numbered_pair_requires_two_distinct_complete_mentions(v, text):
    names = ("廊灯7", "廊灯70")
    room = h.Room("廊", tuple(h.Device(n, "lamp") for n in names))
    with pytest.raises(ValueError):
        v.room_pair(room, text)
    with pytest.raises(ValueError):
        v.question(text, names)


@pytest.mark.parametrize("kind", ["lamp", "curtain", "scene"])
def test_complete_catalog_cannot_be_narrowed_to_two_lamps(v, kind):
    room = h.Room("廊", (h.Device("小灯", "lamp"), h.Device("长灯", "lamp"), h.Device("目标", kind)))
    with pytest.raises(ValueError, match="expected_two_named_lamps"):
        v.room_pair(room, "小灯、长灯和目标都打开")
    with pytest.raises(ValueError, match="expected_two_named_lamps"):
        v.room_pair(room, "小灯和目标都打开" if kind != "lamp" else "小灯打开")


@pytest.mark.parametrize(
    "text,names",
    [
        (TEXT, None),
        (TEXT, ("吊灯",)),
        (TEXT, ("吊灯", "吊灯")),
        (TEXT, ("吊灯", "灯")),
        (TEXT, ("壁灯", "台灯")),
        ("用途和吊灯", ("用途", "吊灯")),
        ("<|" + TEXT, NAMES),
        (TEXT + "\r", NAMES),
        (TEXT + "x" * 300, NAMES),
    ],
)
def test_unscorable(v, text, names):
    with pytest.raises(ValueError):
        v.question(text, names)


@pytest.mark.parametrize(
    "change",
    [
        dict(用途="停"),
        dict(约束="受限"),
        dict(范围="其他"),
        dict(壁灯="不明"),
        dict(壁灯="保留", 吊灯="保留"),
    ],
)
def test_complete_stop(v, change):
    assert v.parse(TEXT, NAMES, raw(**change)) is None


@pytest.mark.parametrize(
    "bad",
    [
        None,
        True,
        raw(范围="本房"),
        raw(额外="关闭"),
        raw(壁灯="亮度35%"),
        raw(吊灯=True),
        '{"用途":"操作",' + raw()[1:],
        "[]",
        "{}",
        "x" * 513,
    ],
)
def test_reject_malformed(v, bad):
    with pytest.raises(ValueError):
        v.parse(TEXT, NAMES, bad)


def test_brightness_must_be_literal_and_unique(v):
    text = "壁灯调到34％，吊灯别动"
    assert v.parse(text, NAMES, raw(壁灯="亮度34%", 吊灯="保留")) == {
        "壁灯": dict(op="bright", value=34),
        "吊灯": dict(op="preserve", value=None),
    }
    with pytest.raises(ValueError):
        v.parse(text, NAMES, raw(壁灯="亮度35%"))
    for t in (text + "再调成45%", text + "还是34%"):
        assert v.parse(t, NAMES, raw(壁灯="亮度34%", 吊灯="关闭")) is None
    assert v.parse(text, NAMES, raw()) is None
    assert v.parse(text, NAMES, raw(壁灯="亮度34%", 吊灯="亮度34%")) is None


def pair(v, *, route="write", answer=True, change=None):
    import home_base_pair_shadow as shadow
    import home_base_turn as turn

    names = ("灯带1", "灯带2")
    t = "灯带1和灯带2一起点亮吧"
    room = h.Room("合成房间", tuple(h.Device(n, "lamp") for n in nine_wire.LAMPS))
    steps = (
        tuple((n, "status" if route == "read" else "on") for n in names) if route in ("read", "write") else ()
    )
    p = _proposal(room, t, h.Decision(route, steps, ()), 17, (), turn.VERSION, turn.binding(room, t))
    payload = raw().replace("壁灯", names[0]).replace("吊灯", names[1])
    if change:
        payload = payload.replace("打开", change, 1)
    rec = shadow.archive(t, "a" * 32, v.digest(v.question(t, names)), payload if answer else None, 740)
    return room, t, p, rec["request"], rec["reply"]


@pytest.mark.parametrize(
    "options,expected",
    [
        ({}, "mock_changed"),
        ({"route": "stop"}, "withheld"),
        ({"route": "mentor"}, "withheld"),
        ({"route": "read"}, "withheld"),
        ({"answer": False}, "withheld"),
        ({"change": "关闭"}, "withheld"),
        ({"change": "保留"}, "withheld"),
    ],
)
def test_only_equal_plans_can_change_mock(v, options, expected):
    from home_base_lamp_rehearsal import rehearse

    args = pair(v, **options)
    copy = deepcopy(args)
    result = rehearse(*args)
    assert result.status == expected and result.physical_commands_sent == 0 and result.restored
    assert result.mock_packets == (2 if expected == "mock_changed" else 0)
    assert args == copy


@pytest.mark.parametrize(
    "where,field,bad",
    [
        (3, "text", "另一条请求"),
        (3, "question_sha256", "f" * 64),
        (3, "request_id", "b" * 32),
        (3, "schema", native_power.SCHEMA),
        (4, "schema", native_power.SCHEMA),
        (4, "source", "independent_pair"),
        (4, "elapsed_ms", True),
        (4, "elapsed_ms", 15001),
        (4, "binding", "b" * 64),
        (4, "raw", None),
        (4, "executed", True),
        (4, "extra", False),
    ],
)
def test_reject_mutated_verdict(v, where, field, bad):
    from home_base_lamp_bridge import compare

    args = pair(v)
    args[where][field] = bad
    with pytest.raises(ValueError):
        compare(*args)


def test_status_may_never_include_a_write(v):
    from home_base_lamp_bridge import compare

    args = pair(v, route="read")
    args[2]["steps"][0]["operation"] = "off"
    with pytest.raises(ValueError, match="invalid_pair_status"):
        compare(*args)


def test_revision_review_uses_its_own_question_and_schema(v):
    import home_base_pair_shadow as shadow
    from home_base_lamp_bridge import compare

    room, text, p, req, rep = pair(v)
    names = v.room_pair(room, text)
    pin = v.digest(v.question(text, names, revision=True))
    with pytest.raises(ValueError, match="wrong_shadow_question"):
        shadow.archive(text, req["request_id"], pin, rep["raw"], 10)
    full = shadow.archive(text, req["request_id"], pin, rep["raw"], 10, revision=True)
    assert full["request"]["schema"] == full["reply"]["schema"] == shadow.REVISION_VERSION
    assert compare(room, text, p, **full).agreement == "equal"
    full["request"]["schema"] = shadow.VERSION
    with pytest.raises(ValueError):
        compare(room, text, p, **full)


def test_protection_replay_stays_bound_to_original_question(v):
    import home_base_pair_shadow as shadow
    from home_base_lamp_bridge import compare

    room, text, p, req, _ = pair(v)
    names = v.room_pair(room, text)
    pin = v.digest(shadow.protection.question(text, names))
    payload = dict(
        不操作的灯="都要调整", 动作之间="普通操作", 涉及范围="仅限这两个对象", 用户最终要求="直接要求操作"
    )
    payload.update(dict.fromkeys(names, "打开"))
    args = (text, req["request_id"], pin, json.dumps(payload, ensure_ascii=False), 35)
    with pytest.raises(ValueError, match="invalid_review_variant"):
        shadow.archive(*args, protect_first=True, revision=True)
    rec = shadow.archive(*args, protect_first=True)
    assert compare(room, text, p, **rec).agreement == "equal"
    rec["reply"]["schema"] = shadow.REVISION_VERSION
    with pytest.raises(ValueError):
        compare(room, text, p, **rec)


def test_explained_replay_cannot_be_relabelled_as_its_predecessor(v):
    import home_base_pair_shadow as shadow
    from home_base_lamp_bridge import compare
    from home_base_pair_methods import EXPLAINED_VERSION, reviewer

    room, text, proposal, req, _ = pair(v)
    names = v.room_pair(room, text)
    pin = v.digest(reviewer(EXPLAINED_VERSION).question(text, names))
    payload = dict(
        不操作的灯="都要调整", 动作之间="普通操作", 涉及范围="仅限这两个对象", 用户最终要求="直接要求操作"
    )
    payload.update(dict.fromkeys(names, "打开"))
    args = (text, req["request_id"], pin, json.dumps(payload, ensure_ascii=False), 35)
    with pytest.raises(ValueError, match="wrong_shadow_question"):
        shadow.archive(*args, protect_first=True)
    rec = shadow.archive(*args, version=EXPLAINED_VERSION)
    assert rec["request"]["schema"] == rec["reply"]["schema"] == EXPLAINED_VERSION
    assert compare(room, text, proposal, **rec).agreement == "equal"
    rec["request"]["schema"] = rec["reply"]["schema"] = shadow.protection.VERSION
    rec["reply"]["binding"] = v.digest([rec["request"], args[3], args[4]])
    with pytest.raises(ValueError):
        compare(room, text, proposal, **rec)


def test_wrong_question_and_fixture(v):
    from home_base_lamp_bridge import compare
    from home_base_pair_shadow import archive

    args = pair(v)
    with pytest.raises(ValueError, match="invalid_shadow_text"):
        archive(None, "a" * 32, "b" * 64, None, 0)
    with pytest.raises(ValueError, match="wrong_shadow_question"):
        archive(args[1], "a" * 32, "b" * 64, None, 0)
    args[3]["lamps"]["灯带1"][0] = int(args[3]["lamps"]["灯带1"][0])
    args[4]["binding"] = v.digest([args[3], args[4]["raw"], args[4]["elapsed_ms"]])
    with pytest.raises(ValueError, match="invalid_shadow_record"):
        compare(*args)
