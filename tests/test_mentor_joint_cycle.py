"""Within-turn reuse must not leak proposals or reinterpret an unrelated refusal."""

import json
from collections import Counter

import pytest

from ldm.mentor import joint_cycle, joint_preserve, nine_wire, web

TEXT = "请打开灯带1，射灯保持原状"
BASE = dict(model=nine_wire.MODEL, mode="advice", executed=False, inference_ms=1)


class Turn:
    def __init__(self):
        self.calls = Counter()
        self.request_ids = []
        self.override = {}
        self.operation = "primary_on"
        self.target = "色温灯1"
        self.purpose = "operate"
        self.vote = "+="
        self.alias_action = "on"

    def score(self, kind, data, text):
        assert text == TEXT
        self.calls[kind] += 1
        if kind == "scene.catalog":
            return BASE | {"action": "delegate"}
        if kind == "room.lamp_goals":
            return BASE | {"action": "clarify", "observed_at": data["observed_at"], "target": self.target}
        if kind == "request.purpose":
            return BASE | {"purpose": self.purpose, "operation": self.operation}
        assert kind == "lamp.observation"
        return BASE | dict(lamp_name=data["lamp_name"], power_before=data["power"], model_action="turn_on")

    def probe(self, kind, data):
        self.calls[kind] += 1
        assert kind == "teacher" and data["local_review"] is True
        self.request_ids.append(data["request_id"])
        target, keep = data["targets"]
        return json.dumps(
            dict(
                request_id=data["request_id"],
                steps=[dict(target=target, action=self.alias_action, value=None)],
                preserve=[keep],
            )
        )

    def choose(self, text):
        assert text == TEXT
        self.calls["joint"] += 1
        rows = joint_preserve.questions(text, joint_cycle.CATALOG)
        predictions = [[int(c == self.vote) for c in codes] for _, _, codes in rows]
        return joint_preserve.score(text, joint_cycle.CATALOG, lambda _: (predictions, 22))

    def complete(self, system, raw, schema, limit):
        field = schema["required"][0]
        key = field if field != "类别" else schema["properties"][field]["enum"][0]
        self.calls[key] += 1
        answers = {
            "设备": {"设备": ["灯带1", "射灯"]},
            "灯带1": {"灯带1": "打开", "射灯": "保持", "其余要求": "无"},
            "地点": {"地点": "默认"},
            "涉及设备": {"涉及设备": ["灯带1", "射灯"], "请求类型": "立即单灯开关", "决定": "立即开启灯带1"},
            "时间": {"时间": "无", "时机": "默认"},
            "对灯带1的要求": {"对灯带1的要求": "要开"},
            "对射灯的要求": {"对射灯的要求": "原样"},
            "不限": {"类别": "不限"},
            "普通": {"类别": "普通"},
            "示例": {"类别": "请求"},
            "开关": {"类别": "保留"},
        }
        return json.dumps(answers[key] | self.override.get(key, {}))

    def run(self):
        return joint_cycle.evaluate(
            TEXT, ballot_for=self.choose, score=self.score, probe=self.probe, complete=self.complete
        )


@pytest.mark.parametrize("op", ["primary_on", "named_power"])
def test_one_pass_per_view_with_private_refusal_intact(op):
    turn = Turn()
    turn.operation = op
    for n in (1, 2):
        baseline, goals = turn.run()
        assert goals == {"灯带1": "on", "射灯": "preserve"}
        assert baseline["计划"] is None and baseline["结果"] == "unconfirmed_roles"
        assert baseline["云端调用"] is baseline["实物写入"] is False
        assert "打开灯带1，射灯保持不变" not in web.render(baseline)
        assert set(turn.calls) - {"lamp.observation"} == {
            "scene.catalog",
            "room.lamp_goals",
            "request.purpose",
            "teacher",
            "joint",
            "设备",
            "灯带1",
            "地点",
            "涉及设备",
            "时间",
            "对灯带1的要求",
            "对射灯的要求",
            "不限",
            "普通",
            "示例",
            "开关",
        }
        assert all(count == n for key, count in turn.calls.items() if key != "lamp.observation")
        assert len(set(turn.request_ids)) == n


@pytest.mark.parametrize(
    "attr,value",
    [
        ("purpose", "report"),
        ("operation", "primary_off"),
        ("target", "色温灯4"),
        ("alias_action", "off"),
    ],
)
def test_incompatible_turn_never_requests_a_joint_vote(attr, value):
    turn = Turn()
    setattr(turn, attr, value)
    assert turn.run()[1] is None
    assert turn.calls["joint"] == 0


@pytest.mark.parametrize("vote", ["=-", "-=", "=+", "stop"])
def test_conflicting_views_do_not_reach_additional_review(vote):
    turn = Turn()
    turn.vote = vote
    assert turn.run()[1] is None and turn.calls["joint"] == 1
    assert not turn.calls["涉及设备"]


@pytest.mark.parametrize(
    "key, wrong",
    [
        ("涉及设备", {"决定": "立即关闭射灯"}),
        ("地点", {"地点": "待核实"}),
        ("灯带1", {"其余要求": "其他设备"}),
        ("设备", {"设备": ["风扇", "射灯"]}),
        ("时间", {"时机": "另有要求"}),
        ("对灯带1的要求", {"对灯带1的要求": "原样"}),
        ("对射灯的要求", {"对射灯的要求": "要关"}),
        ("不限", {"类别": "有要求"}),
        ("普通", {"类别": "时机"}),
        ("示例", {"类别": "示例"}),
        ("开关", {"类别": "其他"}),
    ],
)
def test_every_independent_check_still_vetoes(key, wrong):
    turn = Turn()
    turn.override = {key: wrong}
    assert turn.run()[1] is None and turn.calls[key] == 1
