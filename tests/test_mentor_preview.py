"""Synthetic model receipts only. The manual SSH demo has no hardware interface."""

import json
import sys
from io import StringIO

import pytest

from ldm.mentor import nine_wire as wire
from ldm.mentor.preview import preview
from ldm.mentor.privacy import Context, project
from ldm.mentor.session import worker


@pytest.mark.parametrize("prefix", ["打开", "关", "开", "我想开", "20秒后开", "别关"])
def test_lamp_name_consumes_its_own_prefix(prefix):
    ctx = Context("test", "test", "v1", wire.LAMPS, True, False)
    p = project(prefix + "灯带1", ctx)
    assert len(p.targets) == 1 and p.bindings[p.targets[0]] == ("lamp", "色温灯1")
    assert "带" not in p.text and "1" not in p.text


def test_uses_real_contract_with_no_answer_dependent_state():
    seen = []

    def score(kind, data, text):
        seen.append((kind, data, text))
        if kind == "scene.catalog":
            return {"action": "delegate"}
        return {"observed_at": data["observed_at"], "target": "色温灯1", "action": "turn_on"}

    raw = " 打开灯带1！ "
    got = wire.run(raw, score)
    assert got["executed"] is False and got["result"]["action"] == "turn_on"
    assert [text for _, _, text in seen] == [raw, raw]
    assert seen[0][1]["office_turn"] == seen[1][1]["office_turn"]
    assert wire.synthetic_room("关闭筒灯")["devices"] == seen[1][1]["devices"]


def test_invalid_frame_does_not_produce_candidate():
    with pytest.raises(ValueError, match="unmatched_frame"):
        wire.run("abc", lambda *_: {"action": "delegate"})


def test_simple_request_remains_on_nine():
    def probe(kind, text):
        assert kind == "nine" and text == "打开灯带1"
        return {
            "result": {"action": "turn_on", "target": "色温灯1"},
            "elapsed_ms": 1,
            "model": wire.MODEL,
            "executed": False,
        }

    r = preview("打开灯带1", probe=probe)
    assert r["路径"] == "本地 9B"
    assert r["实物写入"] is r["云端调用"] is False
    assert r["计划"]["步骤"][0]["设备"] == "灯带1"


def test_missing_device_escalates_with_only_projected_fields():
    def probe(kind, data):
        if kind == "nine":
            return {
                "result": {"action": "turn_off", "target": "色温灯4"},
                "elapsed_ms": 1,
                "model": wire.MODEL,
                "executed": False,
            }
        assert kind == "teacher"
        assert all(x not in str(data) for x in ["筒灯", "射灯", "色温灯", "40%"])
        a, b = data["targets"]
        return json.dumps(
            {
                "request_id": data["request_id"],
                "steps": [
                    {"action": "off", "target": a, "value": None},
                    {"action": "bright", "target": b, "value": data["values"][0]},
                ],
                "preserve": [],
            }
        )

    result = preview("关掉射灯，筒灯设为40%", probe=probe)
    assert [v["设备"] for v in result["计划"]["步骤"]] == ["射灯", "筒灯"]
    assert result["计划"]["步骤"][1]["值"] == 40


@pytest.mark.parametrize("text", ["卧室射灯关掉", "爸妈回来后开筒灯", "摄像头打开", "开门"])
def test_unsupported_or_sensitive_stays_local(text):
    def probe(kind, data):
        assert kind == "nine"
        return {"result": {"action": "clarify"}, "elapsed_ms": 1, "model": wire.MODEL, "executed": False}

    assert preview(text, probe=probe)["计划"] is None


def test_worker_protocol_has_no_caller_selected_program(monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", StringIO('{"kind":"write","input":"arbitrary"}\n'))
    exec(worker(), {})
    rows = [json.loads(s) for s in capsys.readouterr().out.splitlines()]
    assert rows == [{"ready": True}, {"failed": True}]
