"""Verify the compact candidate by way of the same full typed reviewer."""

import json
from pathlib import Path

import pytest

from ldm.mentor import keep_framing, pair_review


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_pair_compact as compact
    import home_base_pair_endpoints as endpoints

    def compare(response):
        def complete(prompt, text, schema, limit):
            payload = json.loads(text)
            assert payload["原话"] == "两个目标，另有未登记设备"
            assert payload["登记灯具"] == list(pair_review.nine_wire.LAMPS)
            assert set(schema["required"]) == {"名", "行", "灯"}
            assert schema["properties"]["灯"]["minItems"] == schema["properties"]["灯"]["maxItems"] == 4
            assert json.loads(prompt.splitlines()[-1])["灯的顺序"] == payload["登记灯具"]
            return response

        def ask(*args):
            return endpoints._translate(compact.adapter(complete), *args)

        return pair_review._original("两个目标，另有未登记设备", ask, keep_framing.PROMPT)

    return compact, compare


def test_compact_retains_all_mentions_and_roles(study):
    _, compare = study
    data = compare('{"名":["射灯","灯带2","灯带1","风扇"],"行":"停","灯":["关","无","留","开"]}')
    assert data == {
        "涉及设备": ["射灯", "灯带2", "灯带1", "风扇"],
        "形式": "不能并行执行",
        "灯带1": "关闭",
        "筒灯": "未提及",
        "灯带2": "保持",
        "射灯": "打开",
    }
    data = compare('{"名":["筒灯","灯带2"],"行":"可","灯":["无","调","疑","无"]}')
    assert data["筒灯"] == "设亮度" and data["灯带2"] == "不明" and data["形式"] == "立即调整"


@pytest.mark.parametrize(
    "answer",
    [
        '{"名":[],"行":"可","灯":["开","无","关"]}',
        '{"名":[],"行":"停","灯":["开","无","关","留","调"]}',
        '{"名":[],"行":"可","灯":["开","无","关",false]}',
        '{"名":["射灯","射灯"],"行":"可","灯":["开","无","关","疑"]}',
        '{"名":["射灯"],"灯":["开","无","关","疑"]}',
        '{"名":[],"行":"可","行":"停","灯":["开","无","关","疑"]}',
        '{"名":[],"行":"开","灯":["开","无","关","疑"]}',
        '{"名":[],"行":"停","灯":["开","无","关","疑"],"模式":"直接执行"}',
        '{"名":[],"行":"停","灯":"开无关疑"}',
    ],
)
def test_incomplete_or_ambiguous_review_rejected(study, answer):
    with pytest.raises(ValueError):
        study[1](answer)


def test_other_opinions_are_never_reformatted(study):
    compact, _ = study
    payload = ("unchanged", "原话", {"properties": {"动作": {}}}, 42)
    assert compact.adapter(lambda *args: args)(*payload) == payload


@pytest.mark.parametrize("fault", [None, "partial", "foreign", "omit", "malformed", "duplicate"])
def test_split_cannot_drop_a_check_or_reassign_roles(study, fault):
    from threading import Barrier

    import home_base_pair_endpoints as endpoints

    compact, _ = study
    rendezvous = Barrier(2, timeout=5)

    def complete(prompt, text, schema, limit):
        rendezvous.wait()
        assert json.loads(text)["原话"] == "甲，乙"
        if "形式" in schema["properties"]:
            names = ["甲", "甲"] if fault == "duplicate" else ["甲", "乙", "未登记"]
            data = {"涉及设备": names, "形式": "立即调整"}
            if fault == "omit":
                del data["形式"]
            if fault == "malformed":
                data["涉及设备"] = "甲"
        else:
            data = {"灯带1": "照旧", "筒灯": "未提及", "灯带2": "未提及", "射灯": "点亮"}
            if fault == "partial":
                del data["筒灯"]
            if fault == "foreign":
                data["别的灯"] = "点亮"
        return json.dumps(data)

    def ask(*args):
        return endpoints._translate(compact.split_adapter(complete), *args)

    if fault:
        with pytest.raises(ValueError):
            pair_review._original("甲，乙", ask, keep_framing.PROMPT)
    else:
        data = pair_review._original("甲，乙", ask, keep_framing.PROMPT)
        assert data["涉及设备"] == ["甲", "乙", "未登记"]
        assert data["灯带1"] == "保持" and data["射灯"] == "打开"
