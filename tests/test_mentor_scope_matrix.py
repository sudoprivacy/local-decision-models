import json

import pytest

from ldm.mentor import nine_wire
from ldm.mentor import scope_matrix as study

TEXT = "打开筒灯，射灯和其余灯都关掉"
ROLES = {"甲灯": "开", "乙灯": "关", "余灯": "关", "核对": "完整"}
GOAL = {n: "on" if n == "筒灯" else "off" for n in nine_wire.LAMPS}


def complete_for(**overrides):
    def complete(system, raw, schema, limit):
        assert schema["additionalProperties"] is False
        field = schema["required"][0]
        if field == "甲灯":
            text = json.loads(raw)["原话"]
            assert "筒灯" not in text and "射灯" not in text
            if text.startswith("打开乙灯"):
                return json.dumps(overrides.get("swap", ROLES | {"乙灯": "开", "甲灯": "关"}))
            return json.dumps(ROLES)
        answer = {
            "地点": {"地点": "默认"},
            "片段": {"片段": "其余灯都关掉", "范围": "全体或剩余"},
            "时间": {"时间": "无", "时机": "默认"},
            "类别": {"类别": "请求"},
            "设备": {"设备": ["筒灯", "射灯"]},
        }
        if field != "时间":
            assert TEXT in json.loads(raw).values()
        return json.dumps(overrides.get(field, answer[field]))

    return complete


def invoke(purpose="operate", *, log=None, **overrides):
    def score(kind, obs, text):
        if log is not None:
            log.append((kind, text))
        base = dict(model=nine_wire.MODEL, mode="advice", executed=False, inference_ms=90)
        if kind == "scene.catalog":
            assert text == TEXT
            return dict(base, action="delegate")
        assert kind == "request.purpose" and obs == {}
        return dict(base, purpose=purpose if text == TEXT else "operate")

    return study.study(TEXT, score=score, complete=complete_for(**overrides))


def test_assignment_covers_other_lamps_in_both_directions():
    log = []
    r = invoke(log=log)
    assert r["forward"] == r["reverse"] == GOAL
    assert r["agreed"] and r["with_original"] and r["with_evidence"]
    assert [t for k, t in log] == [TEXT, TEXT]
    assert "normalized_purpose" not in r


@pytest.mark.parametrize("bad", ["灯带10和射灯", "灯带2和筒灯，顺便开灯带20"])
def test_partial_number_cannot_bind_to_a_registered_lamp(bad):
    with pytest.raises(ValueError, match="bad_scope_input"):
        study.parse(bad, complete=lambda *args: pytest.fail("unexpected inference"))


@pytest.mark.parametrize("purpose", ["read", "hold", "rule", "text", "other"])
def test_rewritten_instruction_cannot_override_raw_intent(purpose):
    log = []
    r = invoke(purpose, log=log)
    assert r["agreed"] and not r["with_original"] and not r["with_evidence"]
    assert r["normalized_purpose"] == r["combined_purpose"] == "operate"
    assert len(log) == 4 and TEXT in log[2][1] and TEXT not in log[3][1]
    for name in GOAL:
        assert name in log[3][1]


@pytest.mark.parametrize(
    "change",
    [
        {"设备": {"设备": ["筒灯", "射灯", "电视"]}},
        {"时间": {"时间": "明天", "时机": "另有要求"}},
        {"地点": {"地点": "待核实"}},
        {"类别": {"类别": "示例"}},
        {"片段": {"片段": "灯都开", "范围": "全体或剩余"}},
        {"片段": {"片段": "", "范围": "全体或剩余"}},
        {"片段": {"片段": "", "范围": "仅限点名"}},
        {"swap": ROLES},
        {"swap": ROLES | {"核对": "暂缓"}},
        {"swap": ROLES | {"余灯": "不明"}},
    ],
)
def test_refuse_partial_or_unverified_agreement(change):
    assert not invoke(**change)["with_evidence"]


@pytest.mark.parametrize(
    "text",
    [None, "", "甲灯射灯灯带1", "筒灯", "筒灯射灯灯带1", "筒灯射灯\n", "筒灯射灯<|", "筒灯射灯" + "1" * 300],
)
def test_input_validation_precedes_model_calls(text):
    def fail(*args):
        pytest.fail("unexpected inference")

    with pytest.raises(ValueError, match="bad_scope_input"):
        study.study(text, score=fail, complete=fail)


@pytest.mark.parametrize(
    "raw",
    [
        "{}",
        "null",
        "[]",
        json.dumps(ROLES | {"甲灯": 1}),
        json.dumps(ROLES | {"实控": True}),
        '{"甲灯":"开","乙灯":"关","核对":"完整","余灯":"开","余灯":"关"}',
    ],
)
def test_invalid_model_record(raw):
    with pytest.raises(ValueError):
        study.parse(TEXT, complete=lambda *args: raw)


def test_reject_ambiguous_remainder_and_untrusted_model():
    labels = {"范围": "全体或剩余", "片段": "其余灯"}
    assert not study._scope(TEXT, ["筒灯", "射灯"], GOAL | {"灯带2": "on"}, labels)
    assert not study._scope(TEXT, ["筒灯", "射灯"], dict.fromkeys(GOAL, "preserve"), labels)
    with pytest.raises(ValueError, match="invalid_matrix"):
        study._scope(TEXT, ["筒灯", "射灯"], {"射灯": "on"}, labels)
    with pytest.raises(ValueError, match="invalid_purpose"):
        study._purpose(
            TEXT,
            lambda *args: dict(
                model=nine_wire.MODEL, mode="advice", executed=True, purpose="operate", inference_ms=1
            ),
        )
