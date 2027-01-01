"""The local correction study yields proposals only, and cannot dispatch."""

import json

import pytest

from ldm.mentor import pair_correction as correction

NAMES = ["落地灯", "台灯", "吊灯", "灯带"]
TEXT = "台灯开起来，哎说错了，关台灯，落地灯原样。"
EDIT = {
    "性质": "明确更正",
    "依据": "说错了",
    "涉及设备": ["台灯", "落地灯"],
    "改口对象": "台灯",
    "废止": "开",
    "最后": "关",
    "不动": "落地灯",
}
HISTORY = {
    "一次开关": "足够",
    "两个方向": "只有更正后有效",
    "落地灯": "保持原样",
    "台灯": "灭",
    "吊灯": "未提及",
    "灯带": "未提及",
}


def vote(edit=None, process=None, *, text=TEXT):
    replies = iter([(EDIT | (edit or {}), NAMES), (HISTORY | (process or {}), NAMES[::-1])])
    seen = []

    def complete(prompt, source, schema, limit):
        answer, roster = next(replies)
        assert json.loads(source) == {"登记灯具": roster, "原话": text}
        assert limit == 160 and schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"]) == set(answer)
        seen.append(prompt)
        return json.dumps(answer)

    result = correction.compare(text, NAMES, complete=complete)
    assert len(set(seen)) == 2
    return result


def test_independent_clauses_and_roles():
    assert vote() == correction.Correction("台灯", False, "落地灯")
    assert vote(
        {"废止": "关", "最后": "开"}, {"台灯": "亮"}, text="台灯关上，哎说错了，开台灯，落地灯原样。"
    ) == correction.Correction("台灯", True, "落地灯")


@pytest.mark.parametrize(
    "edit",
    [{"性质": category} for category in ("过程", "不执行", "超出范围", "普通或不明")]
    + [
        {"依据": ""},
        {"依据": "我改主意"},
        {"涉及设备": ["台灯", "台灯"]},
        {"涉及设备": ["台灯"]},
        {"涉及设备": ["台灯", "落地灯", "加湿器"]},
        {"改口对象": "吊灯"},
        {"改口对象": "落地灯", "不动": "台灯"},
        {"不动": "台灯"},
        {"废止": "无"},
        {"废止": "关"},
        {"废止": "关", "最后": "开"},
    ],
)
def test_no_revision_without_exact_evidence(edit):
    assert vote(edit) is None


@pytest.mark.parametrize(
    "reply",
    [
        {"一次开关": "会遗漏"},
        {"一次开关": "不委托"},
        {"两个方向": "都要做"},
        {"两个方向": "其他"},
        {"落地灯": "未提及"},
        {"落地灯": "亮"},
        {"台灯": "亮"},
        {"台灯": "不明"},
        {"台灯": "保持原样"},
        {"吊灯": "灭"},
        {"台灯": "保持原样", "落地灯": "灭"},
    ],
)
def test_process_and_endpoint_disagreements(reply):
    assert vote(process=reply) is None


@pytest.mark.parametrize(
    "data",
    [
        EDIT | {"依据": True},
        EDIT | {"依据": "！" * 49},
        EDIT | {"涉及设备": ["台灯", None]},
        EDIT | {"涉及设备": ["台灯"] * 9},
        EDIT | {"涉及设备": "落地灯台灯"},
        EDIT | {"最后": "打开"},
        EDIT | {"执行": True},
        {"性质": "明确更正"},
        None,
    ],
)
def test_reject_invalid_model_response(data):
    with pytest.raises(ValueError):
        correction.parse(TEXT, NAMES, json.dumps(data))


def test_duplicate_field_is_not_an_edit():
    data = json.dumps(EDIT)
    with pytest.raises(ValueError, match="duplicate_field"):
        correction.parse(TEXT, NAMES, '{"依据":"改口",' + data[1:])


@pytest.mark.parametrize(
    "text, names",
    [
        ("", NAMES),
        (TEXT * 30, NAMES),
        (TEXT + "<|x", NAMES),
        (TEXT + "\r", NAMES),
        (TEXT + "吊灯", NAMES),
        ("把落地灯打开", NAMES),
        ("别关灯带10了，打开灯带10，台灯别动", ["台灯", "灯带1"]),
        (TEXT, None),
        (TEXT, NAMES + ["落地灯"]),
        (TEXT, NAMES + ["灯"]),
        (TEXT, NAMES + ["一次开关"]),
        (TEXT, NAMES + ["无"]),
        (TEXT, ["台灯", None]),
        (TEXT, NAMES + [str(x) for x in range(5)]),
    ],
)
def test_invalid_request_never_reaches_model(text, names):
    with pytest.raises(ValueError):
        correction.compare(text, names, complete=lambda *_: pytest.fail("unexpected call"))


VOTES = ["one", "off", "preserve", "named_now"]
INVENTORY = {"全部设备": ["台灯", "落地灯"], "附加要求": "无"}
RISKS = {"约定时机": "否", "多次变化": "否", "附加事项": "否"}


def answers(scope=None, flags=None):
    return [json.dumps(d) for d in (EDIT, INVENTORY | (scope or {}), RISKS | (flags or {}))]


def test_does_not_replace_the_initial_request():
    jobs = correction.questions(TEXT, NAMES)
    called = []

    def ask(*args):
        called.append(args)
        assert json.loads(args[1])["原话"] == TEXT
        assert "登记灯具" not in json.loads(args[1]) or len(called) == 1
        return answers()[len(called) - 1]

    report = correction.audit(TEXT, NAMES, VOTES, complete=ask)
    assert report.matches
    assert report.correction == correction.Correction("台灯", False, "落地灯")
    assert tuple(called) == jobs
    assert not hasattr(report, "executed")


@pytest.mark.parametrize("idx,code", [(0, "pair"), (1, "on"), (2, "off"), (3, "hold"), (1, None)])
def test_primary_disagreement_is_visible(idx, code):
    votes = VOTES.copy()
    votes[idx] = code
    result = correction.assess(TEXT, NAMES, votes, answers())
    assert result.correction
    assert not result.matches and not result.same_votes


@pytest.mark.parametrize("field", list(RISKS))
def test_any_constraint_is_a_veto(field):
    result = correction.assess(TEXT, NAMES, VOTES, answers(flags={field: "是"}))
    assert result.scope and result.same_votes and not result.unrestricted and not result.matches


@pytest.mark.parametrize(
    "scope",
    [
        {"全部设备": ["落地灯", "台灯", "投影仪"]},
        {"全部设备": ["台灯"]},
        {"全部设备": ["台灯", "台灯"]},
        {"全部设备": ["台灯", "落地灯", "台灯"]},
        {"附加要求": "有"},
    ],
)
def test_extra_or_missing_device(scope):
    result = correction.assess(TEXT, NAMES, VOTES, answers(scope=scope))
    assert not result.scope and not result.matches


@pytest.mark.parametrize(
    "votes,outputs",
    [
        (VOTES[:-1], answers()),
        (VOTES + ["on"], answers()),
        ([True, *VOTES[1:]], answers()),
        (VOTES, answers()[:2]),
        (VOTES, answers(scope={"全部设备": [None]})),
        (VOTES, answers(scope={"全部设备": ["灯"] * 9})),
        (VOTES, answers(flags={"附加事项": "不清楚"})),
        (VOTES, answers(flags={"额外": "是"})),
        (VOTES, answers()[:2] + ['{"附加事项":"否","附加事项":"否"}']),
    ],
)
def test_bad_shape_cannot_agree(votes, outputs):
    with pytest.raises(ValueError):
        correction.assess(TEXT, NAMES, votes, outputs)


def test_record_trace_roundtrip(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_correction_evidence as study

    record = dict(
        room="试验室",
        registered_rooms=["试验室"],
        text=TEXT,
        snapshot=dict(devices=[dict(product_type=3, label=name, state={}) for name in NAMES]),
    )
    batch = study.replay.questions(record, final_state=True)
    vectors = [[float(c == choice) for c in row["codes"]] for row, choice in zip(batch, VOTES, strict=True)]
    trace = study.replay.score_batch(batch, lambda inputs: (vectors, 22), turn_review=True)
    it = iter(answers())
    assert study.audit(record, trace, complete=lambda *_: next(it)).matches

    def fail(*_):
        pytest.fail("unbound evidence sent to model")

    with pytest.raises(ValueError, match="wrong_lamp_goal_trace"):
        study.audit(dict(record, text=TEXT + "。"), trace, complete=fail)
    with pytest.raises(ValueError, match="wrong_lamp_goal_trace"):
        study.audit(record, dict(trace, h="0" * 64), complete=fail)
    assert study.audit(dict(record, text="请开台灯"), trace, complete=fail) is None
    assert study.audit(dict(record, text="台灯打开，落地灯调到45%"), trace, complete=fail) is None
    assert study.audit(dict(record, text="台灯打开，落地灯调到三成"), trace, complete=fail) is None
    assert study.audit(dict(record, text="台灯不管，落地灯调到4500K"), trace, complete=fail) is None
    assert study.audit(dict(record, text=TEXT + "吊灯也不动"), trace, complete=fail) is None
