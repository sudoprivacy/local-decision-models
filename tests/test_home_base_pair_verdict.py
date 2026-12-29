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
