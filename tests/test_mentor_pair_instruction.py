"""Portable room replay and independent review without a live provider or gateway."""

import json
import runpy
import zipfile
from pathlib import Path

import pytest

from ldm.mentor import nine_wire, pair_coverage, pair_review, power_review
from ldm.mentor import pair_instruction as split

SCRIPTS = Path(__file__).parents[1] / "scripts"
NOW = {"用户目的": "交办", "时机": "没有限制", "任务范围": "普通开关或亮度"}


def responses(text, names, first, second, *, fault=None, seen=None):
    def complete(prompt, source, schema, limit):
        data = json.loads(source)
        if seen is not None:
            seen.append(prompt)
        assert schema["additionalProperties"] is False and data["原话"] == text
        if prompt == split.WHEN:
            assert data == {"原话": text} and limit == 80
            assert schema["required"] == list(NOW)
            choices = dict(
                purpose={"用户目的": "非交办"},
                cancel={"用户目的": "全部撤销"},
                time={"时机": "不能一次完成"},
                scope={"任务范围": "另有要求"},
            )
            return json.dumps(NOW | choices.get(fault, {}))
        if prompt == split.ROLES:
            assert data == {"登记灯具": list(names), "原话": text} and limit == 148
            assert schema["required"] == ["涉及设备", *names]
            values = dict.fromkeys(names, "未提及")
            values[first] = "关闭" if fault == "wrong" else "打开"
            values[second] = "关闭" if fault == "change" else "保持"
            if fault == "third":
                extra = next(name for name in names if name not in (first, second))
                values[extra] = "打开"
            values["涉及设备"] = [first, first if fault == "repeat" else second]
            return json.dumps(values)
        if prompt == power_review.SCOPE_REVIEW:
            assert data["登记设备名"] == list(names)
            return json.dumps({"地点": "待核实" if fault == "place" else "默认"})
        assert data == {"原话": text}
        if prompt == pair_review.ORDER_PROMPT:
            return json.dumps({"时序判断": "明确时序词" if fault == "sequence" else "没有时序词"})
        if prompt == pair_coverage.SPEECH:
            return json.dumps({"类别": "示例" if fault == "quote" else "请求"})
        assert prompt == pair_coverage.PROMPT
        return json.dumps({"类别": pair_coverage.OTHER if fault == "missing" else pair_coverage.KEEP})

    return complete


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "purpose",
        "time",
        "scope",
        "cancel",
        "quote",
        "place",
        "sequence",
        "wrong",
        "missing",
        "repeat",
        "third",
        "alias",
        "nine",
    ],
)
def test_independent_fields_and_every_existing_veto(fault):
    text = "灯带1开起来，筒灯不用调"
    seen = []
    complete = responses(text, nine_wire.LAMPS, "灯带1", "筒灯", fault=fault, seen=seen)

    def score(schema, frame, utterance):
        assert (schema, frame, utterance) == ("request.purpose", {}, text)
        return dict(
            model=nine_wire.MODEL,
            mode="advice",
            executed=False,
            inference_ms=10,
            purpose="read" if fault == "nine" else "operate",
        )

    def roles(payload):
        assert payload["local_review"] and all(n not in payload["instruction"] for n in nine_wire.LAMPS)
        first, second = payload["targets"]
        return json.dumps(
            dict(
                request_id=payload["request_id"],
                steps=[dict(target=first, action="off" if fault == "alias" else "on", value=None)],
                preserve=[second],
            )
        )

    answer = split.evaluate_complete(text, score=score, complete=complete, roles=roles)
    assert len(seen) == len(set(seen)) == 6
    if fault is None:
        assert answer["goals"] == {
            "灯带1": dict(op="on", value=None),
            "筒灯": dict(op="preserve", value=None),
        }
    else:
        assert "goals" not in answer


@pytest.mark.parametrize(
    "raw",
    [
        "[]",
        "{}",
        '{"用户目的":"交办","用户目的":"非交办"}',
        json.dumps(NOW | {"额外": True}),
        json.dumps(NOW | {"时机": False}),
        json.dumps(NOW | {"任务范围": "随便"}),
    ],
)
def test_unrecognized_instruction_cannot_give_a_vote(raw):
    with pytest.raises(ValueError):
        split.classify("一句话", lambda *_: raw)


@pytest.mark.parametrize("names", [[], ["灯"], ["灯", "灯"], ["形式", "灯"], ["涉及设备", "灯"]])
def test_no_ambiguous_inventory(names):
    with pytest.raises(ValueError):
        split.read_roles("测试", names, lambda *_: pytest.fail("invalid input reached model"))


def test_comparison_changes_only_the_independent_question(tmp_path):
    build = runpy.run_path(str(SCRIPTS / "build_mentor_native.py"))["build"]
    a, b = tmp_path / "trial.pyz", tmp_path / "base.pyz"
    assert build(a, instruction_keep_review=True) == build(
        tmp_path / "again.pyz", instruction_keep_review=True
    )
    build(b, contrast_keep_review=True)
    with pytest.raises(ValueError, match="multiple_studies"):
        build(a, instruction_keep_review=True, effect_keep_review=True)
    with zipfile.ZipFile(a) as new, zipfile.ZipFile(b) as old:
        assert set(new.namelist()) == set(old.namelist()) | {"mentor/pair_instruction.py"}
        for name in old.namelist():
            assert new.read(name) == old.read(name).replace(
                b"from .pair_review import evaluate_complete",
                b"from .pair_instruction import evaluate_complete",
            )
        assert (
            new.read("mentor/pair_instruction.py") == Path(split.__file__).read_text(encoding="utf8").encode()
        )


@pytest.mark.parametrize(
    "fault",
    [None, "change", "wrong", "third", "repeat", "cancel", "purpose", "time", "scope", "place", "sequence"],
)
def test_registered_names_and_literal_aliases(tmp_path, monkeypatch, fault):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import home_base_catalog_pair_audit as check

    s = check.service
    text = "雾灯打开，色温灯2别调"
    devices = [
        dict(label=f"色温灯{i}", display_name=n, product_type=3, state={})
        for i, n in enumerate(["雾灯", "书灯", "木灯"], 1)
    ]
    source = tmp_path / "catalog.json"
    source.write_bytes(
        s.encoded(dict(room="阅览室", registered_rooms=["阅览室"], snapshot=dict(devices=devices)))
    )
    pin = s.sha(source.read_bytes())
    req = s.packet("b" * 64, pin, text, registered_names=True, lamp_sets=True, room_options=True)
    plan = dict(
        schema="home.turn.experiment.v1",
        mode="advice",
        executed=False,
        request_binding="c" * 64,
        inference_ms=51,
        route="write",
        steps=[dict(device="雾灯", operation="on")],
        preserve=["书灯"],
    )

    def run(plan, utterance=text):
        ans = dict(
            schema=req["schema"],
            plan=plan,
            cloud=False,
            scheduled=False,
            planner_ms=52,
            batches=1,
            scope_batches=0,
            binding=s.wire.digest([req, plan, 52, 1, 0]),
        )
        return check.audit(
            req, ans, source=source, catalog_pin=pin, kit_pin="b" * 64, text=utterance, complete=complete
        )

    seen = []
    complete = responses(text, ["雾灯", "色温灯2", "木灯"], "雾灯", "色温灯2", fault=fault, seen=seen)
    assert run(plan).agreement is (fault is None)
    assert len(seen) == 4
    seen.clear()
    assert run(plan | {"preserve": []}) is None
    assert run(plan | {"preserve": ["木灯"]}) is None
    assert run(plan | {"route": "stop", "steps": [], "preserve": []}) is None
    with pytest.raises(ValueError):
        run(plan, text + "。")
    source.write_bytes(source.read_bytes() + b" ")
    with pytest.raises(ValueError):
        run(plan)
    assert not seen


@pytest.mark.parametrize(
    "prior, current, accepted", [(False, None, False), (True, True, True), (True, False, False)]
)
def test_second_process_judgment_is_only_a_veto(monkeypatch, prior, current, accepted):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import home_base_catalog_pair_audit as check

    calls = []
    text = "竹灯先亮再灭，木灯保持"

    def complete(prompt, source, schema, limit):
        assert prompt == check.PROCESS and json.loads(source) == {"原话": text}
        assert schema["required"] == ["时序判断"] and limit == 24
        calls.append(prompt)
        return json.dumps({"时序判断": "没有时序词" if current else "明确时序词"})

    def run():
        return check.audit_with_process(
            {}, {}, source=None, catalog_pin="p", kit_pin="k", text=text, complete=complete
        )

    monkeypatch.setattr(check, "audit", lambda *a, **kw: None)
    assert run() is None and not calls
    raw = check.Audit(prior, split.Instruction(*NOW.values()), True, True)
    monkeypatch.setattr(check, "audit", lambda *a, **kw: raw)
    final = run()
    assert final.original is raw
    assert final.process_compatible is current
    assert final.agreement is accepted
    assert len(calls) == int(prior)
    assert not check.ProcessAudit(raw, None).agreement
    if not prior:
        assert not check.ProcessAudit(raw, True).agreement


@pytest.mark.parametrize(
    "bad", ["{}", "null", '{"时序判断":"不清楚"}', '{"时序判断":"没有时序词","时序判断":"没有时序词"}']
)
def test_bad_process_answer_is_never_agreement(monkeypatch, bad):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import home_base_catalog_pair_audit as check

    if bad.count("时序判断") == 2:
        with pytest.raises(ValueError):
            check.check_process("点亮木灯", lambda *_: bad)
    else:
        assert not check.check_process("点亮木灯", lambda *_: bad)
