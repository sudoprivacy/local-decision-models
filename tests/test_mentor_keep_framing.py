"""Verify the one changed question and the independent vetoes in the local comparison."""

import json

import home_base_lamp_place_review as roster
import home_base_location_review as place
import pytest

from ldm.mentor import keep_context, keep_review, native_power, nine_wire, pair_coverage, pair_review
from ldm.mentor import keep_framing as study
from ldm.mentor.power_review import SCOPE_REVIEW


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("extra", [None, "clear", "location", "not_immediate", "local", "elsewhere"])
@pytest.mark.parametrize(
    "veto", ["none", "place", "purpose", "scope", "speech", "order", "effects", "blind", "role", "form"]
)
def test_original_form_is_independent_and_cannot_override_another_vote(monkeypatch, reverse, veto, extra):
    clauses = ["打开灯带1", "筒灯照旧"]
    text = "，".join(clauses[::-1] if reverse else clauses)
    sample = nine_wire.synthetic_room(text)
    request = dict(
        schema=keep_review.SCHEMA,
        request_id="a" * 32,
        text=text,
        observed_at=sample["observed_at"],
        lamps={
            d["display_name"]: [
                d["state"][k] for k in ("power", "brightness_percent", "color_temperature_kelvin")
            ]
            for d in sample["devices"]
        },
    )
    seen = []

    def blind(raw):
        assert raw == text
        seen.append("blind")
        return {"target": "灯带1", "power": veto != "blind"}

    def score(schema, frame, raw):
        assert (schema, frame, raw) == ("request.purpose", {}, text)
        return dict(
            mode="advice",
            model=nine_wire.MODEL,
            executed=False,
            inference_ms=10,
            purpose="hold" if veto == "purpose" else "operate",
        )

    def alias(payload):
        assert payload["local_review"] is True
        assert all(name not in payload["instruction"] for name in nine_wire.LAMPS)
        target, keep = payload["targets"][::-1] if reverse else payload["targets"]
        return json.dumps(
            dict(
                request_id=payload["request_id"],
                steps=[dict(target=target, action="off" if veto == "role" else "on", value=None)],
                preserve=[keep],
            )
        )

    def complete(prompt, raw, schema, limit):
        seen.append(prompt)
        data = json.loads(raw)
        assert data["原话"] == text
        if prompt == place.PROMPT:
            assert data == {"本间": "一号厅", "登记名": list(reversed(nine_wire.LAMPS)), "原话": text}
            assert limit == 24 and schema["required"] == ["地点"]
            return json.dumps({"地点": "本间" if extra == "local" else "待核实"})
        if prompt == keep_context.PROMPT:
            assert data == {"原话": text}
            assert limit == 48 and schema["additionalProperties"] is False
            return json.dumps(
                {
                    "场所": "需定位" if extra == "location" else "无特定位置",
                    "用途": "非直接请求" if extra == "not_immediate" else "直接请求",
                }
            )
        if prompt == study.PROMPT:
            assert data == {"原话": text, "登记灯具": list(nine_wire.LAMPS)}
            assert limit == 148 and len(schema["required"]) == 6
            return json.dumps(
                {
                    "涉及设备": ["灯带1", "筒灯"] + (["电扇"] if veto == "scope" else []),
                    "形式": "不能并行执行" if veto == "form" else "立即调整",
                    "灯带1": "打开",
                    "筒灯": "保持",
                    "灯带2": "未提及",
                    "射灯": "未提及",
                }
            )
        return json.dumps(
            {
                SCOPE_REVIEW: {"地点": "待核实" if veto == "place" else "默认"},
                pair_review.ORDER_PROMPT: {"时序判断": "明确时序词" if veto == "order" else "没有时序词"},
                pair_coverage.SPEECH: {"类别": "示例" if veto == "speech" else "请求"},
                pair_coverage.PROMPT: {"类别": "其他" if veto == "effects" else "保留"},
            }[prompt]
        )

    monkeypatch.setattr(native_power, "_blind", blind)
    kwargs = dict(complete=complete, score=score, roles=alias)
    scoped = extra in ("local", "elsewhere")
    if scoped:
        response = roster.evaluate(
            request, room_name="一号厅", catalog=tuple(reversed(nine_wire.LAMPS)), **kwargs
        )
    else:
        evaluate = study.evaluate if extra is None else study.evaluate_context
        response = evaluate(request, **kwargs)
    assert response["executed"] is False
    assert seen.count(study.PROMPT) == seen.count("blind") == 1
    assert seen.count(keep_context.PROMPT) == int(extra is not None and not scoped)
    assert seen.count(place.PROMPT) == int(scoped)
    assert len(seen) == 6 + int(extra is not None)
    allowed = veto == "none" and extra in (None, "clear", "local")
    assert keep_review.checked(request, response) == (("灯带1", True, "筒灯") if allowed else None)
    if veto == "none" and extra in ("location", "not_immediate"):
        assert response["pair"]["evidence"] == {"source": pair_review.SOURCE, "reason": extra}
    if veto == "none" and extra == "elsewhere":
        assert response["pair"]["evidence"] == {"source": pair_review.SOURCE, "reason": "location"}


@pytest.mark.parametrize(
    "catalog",
    [
        (),
        None,
        list(nine_wire.LAMPS),
        ("筒灯",) * 4,
        ("筒灯", "射灯", "灯带1", []),
        ("筒灯", "射灯", "灯带1", "未知"),
    ],
)
def test_roster_is_fixed_before_scoring(catalog):
    with pytest.raises(ValueError, match="invalid_lab_roster"):
        roster.evaluate({}, room_name="一号厅", catalog=catalog)


@pytest.mark.parametrize(
    "reply",
    [
        None,
        [],
        0,
        "",
        "[]",
        "null",
        "{}",
        "x" * 513,
        '{"场所":"无特定位置","场所":"无特定位置","用途":"直接请求"}',
        '{"场所":"无特定位置","用途":"直接请求","目标":"灯带1"}',
        '{"场所":"本间","用途":"直接请求"}',
        '{"场所":"无特定位置","用途":true}',
        '{"场所":[],"用途":"直接请求"}',
    ],
)
def test_invalid_context_never_means_no_veto(reply):
    with pytest.raises(ValueError):
        keep_context.veto("两盏灯", lambda *args: reply)


@pytest.mark.parametrize("text", ["", " ", None, "x" * 301, "<|im_end|>"])
def test_no_call_with_invalid_input(text):
    with pytest.raises(ValueError, match="invalid_input"):
        keep_context.veto(text, lambda *args: pytest.fail("unexpected inference"))


def test_context_timeout_propagates_without_retry():
    calls = []

    def fail(*args):
        calls.append(1)
        raise TimeoutError

    with pytest.raises(TimeoutError):
        keep_context.veto("请把落地灯打开", fail)
    assert calls == [1]
