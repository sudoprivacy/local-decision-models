"""Verify the one changed question and the independent vetoes in the local comparison."""

import json

import pytest

from ldm.mentor import keep_framing as study
from ldm.mentor import keep_review, native_power, nine_wire, pair_coverage, pair_review
from ldm.mentor.power_review import SCOPE_REVIEW


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "veto", ["none", "place", "purpose", "scope", "speech", "order", "effects", "blind", "role", "form"]
)
def test_original_form_is_independent_and_cannot_override_another_vote(monkeypatch, reverse, veto):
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
    response = study.evaluate(request, complete=complete, score=score, roles=alias)
    assert response["executed"] is False
    assert seen.count(study.PROMPT) == seen.count("blind") == 1 and len(seen) == 6
    assert keep_review.checked(request, response) == (("灯带1", True, "筒灯") if veto == "none" else None)
