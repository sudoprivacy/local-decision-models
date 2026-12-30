"""Synthetic preview controls. None of these tests open a socket."""

import json
from copy import deepcopy
from functools import partial
from pathlib import Path

import pytest

from ldm.mentor import keep_semantics as sem
from ldm.mentor import nine_wire

TEXT = "把灯带1打开，筒灯别动"
PAIR = ("灯带1", "筒灯")


def answer(**changes):
    row = dict.fromkeys(nine_wire.LAMPS, "未提到")
    row.update(用途="现在一次完成", 范围="仅本房登记灯具", 灯带1="开启", 筒灯="保持原样")
    row.update(changes)
    return json.dumps(row, ensure_ascii=False)


def test_one_blind_question_uses_original_and_roster_only():
    calls = []

    def complete(prompt, source, schema, tokens):
        calls.append(source)
        assert json.loads(source) == {"登记灯具": list(reversed(nine_wire.LAMPS)), "原话": TEXT}
        assert tokens == 128 and schema["additionalProperties"] is False
        assert set(schema["required"]) == set(json.loads(answer()))
        return answer()

    vote, reason = sem.classify(TEXT, complete=complete, reverse=True)
    assert vote == ("灯带1", True, "筒灯") and reason == "match" and len(calls) == 1
    assert sem.parse(TEXT, PAIR, answer(灯带1="关闭"))["灯带1"] == dict(op="off", value=None)


@pytest.mark.parametrize(
    "text", ["", "灯带1", "灯带1和筒灯和射灯", "<|" + TEXT, TEXT + "\n", TEXT * 32, None]
)
def test_input_before_completion(text):
    with pytest.raises(ValueError):
        sem.classify(text, complete=lambda *_: pytest.fail("unexpected call"))


@pytest.mark.parametrize(
    "changes",
    [
        {"用途": "查询或文字"},
        {"用途": "取消全部"},
        {"用途": "有先后或条件或时间"},
        {"范围": "其他地点"},
        {"范围": "还有别的设备或要求"},
        {"射灯": "关闭"},
        {"筒灯": "开启"},
        {"筒灯": "未提到"},
        {"灯带1": "其他或不确定"},
        {"灯带1": "保持原样"},
    ],
)
def test_incomplete_or_other_roles_are_not_equal_to_keep(changes):
    assert sem.parse(TEXT, PAIR, answer(**changes)) is None


@pytest.mark.parametrize(
    "response", ["{}", "[]", answer(灯带1=True), answer(新灯="关闭"), '{"用途":"取消全部",' + answer()[1:]]
)
def test_bad_or_duplicate_data(response):
    with pytest.raises(ValueError):
        sem.parse(TEXT, PAIR, response)


def test_each_question_binds_the_pair():
    with pytest.raises(ValueError):
        sem.question(TEXT, ("灯带1", "射灯"))
    with pytest.raises(ValueError):
        sem.unchanged(TEXT, "射灯", lambda *_: pytest.fail())


@pytest.fixture()
def sample(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_keep_preview as hp
    from home_base_plan_coverage import PREVIEW_VERSION

    rec = dict(
        text=TEXT,
        room="客厅",
        registered_rooms=["客厅"],
        snapshot=dict(devices=[dict(label=n, product_type=3, state={}) for n in nine_wire.LAMPS]),
    )
    p = dict(
        schema=hp.turn.VERSION,
        mode="advice",
        executed=False,
        inference_ms=10,
        request_binding=hp.turn.binding(hp._input(rec), TEXT),
        route="write",
        steps=[dict(device="灯带1", operation="on")],
        preserve=["筒灯"],
    )
    first = dict(
        trial=PREVIEW_VERSION,
        record=hp.sha256(hp.encoded(rec)).hexdigest(),
        explicit_preserve=["筒灯"],
        withdrawn=[],
        plan=p,
    )
    return partial(hp.review, check_keep="contrast"), [rec, first, deepcopy(first)]


def completion(semantic=None, final=None):
    def complete(_, source, schema, tokens):
        if tokens == 128:
            return semantic if semantic is not None else answer()
        assert tokens == 48 and json.loads(source) == {"原话": TEXT, "指定的灯": "筒灯"}
        return final if final is not None else '{"原先灭着":"灭","原先亮着":"亮"}'

    return complete


def test_host_preview_is_only_a_plan(sample):
    run, args = sample
    frozen = deepcopy(args)
    out = run(*args, completion())
    assert args == frozen
    assert out["结果"] == "verified" and out["计划"] == dict(
        步骤=[dict(设备="灯带1", 动作="on", 值=None)], 保持原状=["筒灯"]
    )
    assert out["实物写入"] is out["云端调用"] is False


@pytest.mark.parametrize(
    "raw",
    [
        '{"原先灭着":"亮","原先亮着":"亮"}',
        '{"原先灭着":"灭","原先亮着":"灭"}',
        '{"原先灭着":"不确定","原先亮着":"亮"}',
        '{"原先灭着":"亮","原先灭着":"灭","原先亮着":"亮"}',
        "{}",
    ],
)
def test_final_state_veto_also_applies_to_unchanged(sample, raw):
    run, args = sample
    for receipt in args[1:]:
        receipt["plan"]["steps"][0]["operation"] = "off"
    proposal = answer(灯带1="关闭")
    out = run(*args, completion(proposal, raw))
    assert not out["计划"] and "已核实灯态" not in out
    assert run(*args, completion(proposal))["结果"] == "verified_unchanged"


@pytest.mark.parametrize(
    "key,value", [("inference_ms", -1), ("executed", True), ("request_binding", "b" * 64)]
)
def test_reject_unbound_or_executed_second_receipts(sample, key, value):
    run, args = sample
    args[2]["plan"][key] = value
    assert run(*args, lambda *_: pytest.fail())["结果"] == "local_failed"


@pytest.mark.parametrize("kind", ["changed", "stop", "withdrawn", "record", "mentor", "read"])
def test_no_semantic_recovery_after_refusal_or_change(sample, kind):
    run, args = sample
    if kind == "changed":
        args[2]["plan"]["steps"][0]["operation"] = "off"
    elif kind == "record":
        args[1]["record"] = "c" * 64
    elif kind == "withdrawn":
        args[2].update(explicit_preserve=[], withdrawn=["筒灯"])
    else:
        for rec in args[1:]:
            rec.update(explicit_preserve=[])
            steps = [dict(device=n, operation="status") for n in PAIR] if kind == "read" else []
            rec["plan"].update(route=kind, steps=steps, preserve=[])
    out = run(*args, lambda *_: pytest.fail())
    assert out["计划"] is None
    assert (out["结果"] == "mentor_requested") == (kind == "mentor")


@pytest.mark.parametrize("label", ["原状", "亮", "灭", "不明", "invalid"])
def test_endpoint_checks_only_the_protected_lamp(sample, label):
    run, args = sample

    def complete(_, source, schema, limit):
        if limit == 128:
            return answer()
        assert limit == 32 and json.loads(source) == {"原话": TEXT, "只问哪盏灯": "筒灯"}
        return json.dumps({"目标": label})

    verdict = run(*args, complete, check_keep="endpoint")
    assert bool(verdict["计划"]) == (label == "原状")
    assert verdict["实物写入"] is False


def test_alternative_controls_are_explicit(sample):
    run, args = sample
    assert run(*args, completion(), check_keep="none")["结果"] == "verified"

    def original(*a):
        return answer() if a[-1] == 128 else '{"类别":"另有要求"}'

    assert run(*args, original, check_keep="original")["结果"] == "uncertain_keep"
    assert run(*args, completion(answer(筒灯="开启", 灯带1="保持原样")))["计划"] is None
    with pytest.raises(ValueError):
        run(*args, completion(), check_keep="typo")
