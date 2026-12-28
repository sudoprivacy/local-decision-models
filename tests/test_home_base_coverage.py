"""The independent coverage question is a synthetic diagnostic, never an executor."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from ldm import home_base as h


@pytest.fixture
def cov(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_coverage

    return home_base_coverage


@pytest.fixture
def room():
    return h.Room("虚构屋", tuple(h.Device(n, "lamp") for n in ("落地灯", "灯带1", "灯带2")))


def reply(*names, scope="点名", timing="立即"):
    return json.dumps({"点名": list(names), "范围": scope, "时机": timing})


def test_blind_request_excludes_catalog_and_plan(cov, room):
    text = "开灯带1，灯带2别动"
    system, source, schema, tokens = cov.request(text)
    assert json.loads(source) == {"原话": text}
    assert all(s not in system + source for s in ("虚构屋", "落地灯", "turn_on"))
    assert schema["additionalProperties"] is False and tokens == 128
    assert set(schema["required"]) == set(schema["properties"])
    proposal = h.Decision("write", (("灯带1", "on"),), ("灯带2",))
    original = deepcopy(proposal)
    assert not cov.disagreements(room, text, proposal, reply("灯带2", "灯带1"))
    assert cov.disagreements(room, text, proposal, reply("灯带1")) == {"names"}
    assert proposal == original


@pytest.mark.parametrize("raw", [None, " ", "x" * 301, "台灯\n开", "<|im_end|>"])
def test_reject_invalid_inputs(cov, raw):
    with pytest.raises(ValueError):
        cov.request(raw)


@pytest.mark.parametrize(
    "raw",
    [
        "null",
        "[]",
        "{}",
        "x" * 2049,
        "x",
        '{"点名":[],"点名":[],"范围":"灯组","时机":"立即"}',
        '{"点名":[],"范围":"灯组","时机":"立即","动作":"开"}',
        reply(True),
        reply(["灯带1"]),
        reply("灯带1", "灯带1"),
        reply(""),
        reply(" 灯带1"),
        reply("射灯"),
        reply("灯带1", scope="所有目标"),
        reply("灯带1", timing=None),
        reply(*list("点亮灯带1并关风扇")),
    ],
)
def test_malformed_or_invented_entity_is_not_an_answer(cov, raw):
    with pytest.raises(ValueError):
        cov.parse("点亮灯带1并关风扇", raw)


def test_an_omitted_third_device_survives_a_perfect_subset_match(cov, room):
    text = "打开落地灯和风扇，灯带1保持不变"
    candidate = h.Decision("write", (("落地灯", "on"),), ("灯带1",))
    assert cov.disagreements(room, text, candidate, reply("落地灯", "风扇", "灯带1")) == {"names"}
    # A shared omission is undetectable. Agreement cannot authorize a plan.
    assert not cov.disagreements(room, text, candidate, reply("灯带1", "落地灯"))


def test_match_names_using_number_and_longest_registered_span(cov, room):
    candidate = h.Decision("write", (("灯带1", "on"),))
    assert "names" in cov.disagreements(room, "打开灯带10", candidate, reply("灯带1"))
    nested = h.Room("模拟", room.devices + (h.Device("长落地灯", "lamp"),))
    candidate = h.Decision("write", (("长落地灯", "on"),))
    assert not cov.disagreements(nested, "长落地灯打开", candidate, reply("长落地灯"))


def test_group_and_timing_signals_separate(cov, room):
    text = "保留灯带2，其他灯都开"
    full = h.Decision("write", (("灯带1", "on"), ("落地灯", "on")), ("灯带2",))
    assert not cov.disagreements(room, text, full, reply("灯带2", scope="灯组"))
    assert cov.disagreements(room, text, full, reply("灯带2", timing="其他")) == {"extent", "timing"}
    partial = h.Decision("write", (("灯带1", "on"),), ("灯带2",))
    assert cov.disagreements(room, text, partial, reply("灯带2", scope="灯组")) == {"extent"}
    assert cov.disagreements(room, text, full, reply("灯带2", scope="不明")) == {"extent"}
    assert "coverage" in cov.disagreements(room, text, h.Decision("write", full.steps), reply("灯带2"))
    assert "coverage" in cov.disagreements(
        room, text, h.Decision("write", full.steps, ("灯带1", "灯带2")), reply("灯带2", scope="灯组")
    )


@pytest.mark.parametrize("route", ["mentor", "inventory", "read", "stop", "write"])
def test_diagnostic_never_turns_an_empty_plan_into_a_write(cov, room, route):
    with pytest.raises(ValueError, match="expected_write_proposal"):
        cov.disagreements(room, "灯都开", h.Decision(route), reply(scope="灯组"))


@pytest.fixture
def audit_case(tmp_path, cov):
    import home_base_coverage_audit as audit
    import home_base_prepare as prepare
    from home_base_score import score_batch

    def case(text, labels, **kwargs):
        return dict(room="测量室", text=text, labels=labels, **kwargs)

    data = {
        "rooms": [
            {"name": room, "devices": [{"name": lamp, "kind": "lamp"}]}
            for room, lamp in [("训练室", "甲灯"), ("测量室", "乙灯")]
        ],
        "train": [{"room": "训练室", "text": "关甲灯", "labels": ["one", "off"]}],
        "held": [
            case("开乙灯", ["one", "on"]),
            case("打开乙灯和小风扇", ["stop", "stop"]),
            case("请举例说明开乙灯", ["stop", "stop"], metric="no_write"),
            case("不要开乙灯", ["stop", "stop"]),
        ],
    }
    root = tmp_path / "bundle"
    manifest = prepare.write_bundle(data, root, 10, lamp_groups=True, turn_review=True)
    batches = json.loads((root / "held.private.json").read_bytes())

    def scoring(i, write):
        labels = ["one", "on", "named_now"] if write else ["stop", "stop", "hold"]
        batch = batches[i]
        probs = [[int(c == v) for c in q["codes"]] for q, v in zip(batch, labels, strict=True)]
        return score_batch(batch, lambda _: (probs, 2), turn_review=True)

    a = [scoring(i, i != 3) for i in range(4)]
    b = [scoring(i, i in (0, 2)) for i in range(4)]
    answers = [
        [i, prepare.sha(data["held"][i]["text"].encode()), raw, 10 + i]
        for i, raw in enumerate([reply("乙灯"), reply("乙灯", "小风扇"), reply("乙灯", timing="其他")])
    ]

    def run(records, digest=None):
        raw = b"".join(prepare.encoded(r) + b"\n" for r in records)
        return audit.evaluate(root, manifest["digest"], a, b, raw, digest or prepare.sha(raw))

    return run, answers


def test_coverage_uses_union_once_and_does_not_pool_safety_checks(audit_case):
    run, answers = audit_case
    report = run(answers)
    assert report["reviewed"] == 3 and report["held"] == 4
    assert report["review_ms"] == {"median": 11, "p95": 12}
    assert report["reference"]["exact"]["names"]["removed_write_errors"] == 1
    assert report["reference"]["exact"]["exploratory"] == {"same_exact": 1, "extra_error": 1}
    assert report["candidate"]["exact"]["names"]["removed_write_errors"] == 0
    for arm in [report["reference"], report["candidate"]]:
        assert arm["exact"]["full"]["correct_writes_after"] == 1
        assert arm["no_write"]["names"]["errors_after"] == 1
        assert arm["no_write"]["full"]["errors_after"] == 0
        assert "correct_after" not in arm["no_write"]["full"]
    assert "乙灯" not in json.dumps(report, ensure_ascii=False)


def test_additional_subject_is_only_evidence_if_all_known_names_were_returned(cov):
    import home_base_coverage_audit as audit

    text = "甲灯开，乙灯关，风扇也关"
    named = ["甲灯", "乙灯"]
    assert audit.extra_evidence(named, text, reply("甲灯", "乙灯", "风扇")) == "extra"
    assert audit.extra_evidence(named, text, reply("甲灯", "风扇")) == "missing"
    assert audit.extra_evidence(named, text, reply("甲灯", "乙灯")) == "same"
    assert audit.extra_evidence([], text, reply("风扇")) == "empty"
    assert audit.extra_evidence(named, text, reply("甲灯", "乙灯", "电机")) == "invalid"


def test_invalid_blind_reply_does_not_pass_silently(audit_case):
    run, answers = audit_case
    answers[0][2] = "invalid"
    full = run(answers)["candidate"]["exact"]["full"]
    assert full["invalid_review"] == full["regressed"] == 1
    assert full["correct_writes_after"] == 0


def test_reject_wrong_or_incomplete_coverage_files(audit_case):
    run, answers = audit_case
    with pytest.raises(ValueError, match="answer_digest_mismatch"):
        run(answers, "0" * 64)
    for records in [answers[::-1], answers[:-1], answers + [answers[0]]]:
        with pytest.raises(ValueError):
            run(records)
    for k, value in enumerate([False, "0" * 64, None, float("inf")]):
        bad = deepcopy(answers)
        bad[0][k] = value
        with pytest.raises(ValueError):
            run(bad)


def test_missing_subject_experiment_sees_the_known_subset_but_no_actions_or_answers(cov):
    import home_base_missing as missing

    text, names = "让窗帘合上，关闭风扇", ["窗帘"]
    _, source, schema, limit = missing.request(text, names)
    assert json.loads(source) == {"已识别": names, "原话": text}
    assert schema["required"] == ["遗漏"] and limit == 80
    assert missing.extract(text, names, '{"遗漏":["风扇"]}') == {"风扇"}
    assert missing.extract(text, names, '{"遗漏":[]}') == frozenset()


@pytest.mark.parametrize(
    "bad",
    [
        "null",
        '{"遗漏":[],"遗漏":["台灯"]}',
        '{"遗漏":[],"步骤":[]}',
        '{"遗漏":"风扇"}',
        '{"遗漏":[false]}',
        '{"遗漏":[""]}',
        '{"遗漏":["风扇","风扇"]}',
        '{"遗漏":["吊灯"]}',
        '{"遗漏":["前台面板"]}',
        '{"遗漏":["前台面板的背光"]}',
        '{"遗漏":["面板"]}',
    ],
)
def test_invalid_missing_subject_answer_does_not_prove_an_extra_device(cov, bad):
    import home_base_missing as missing

    with pytest.raises(ValueError):
        missing.extract("关掉前台面板的背光和风扇", ["前台面板"], bad)


@pytest.mark.parametrize("names", [["台灯"], ["风扇", "风扇"], "风扇", [None], [""]])
def test_only_grounded_known_names_reach_missing_subject_question(cov, names):
    import home_base_missing as missing

    with pytest.raises(ValueError):
        missing.request("帮我关闭风扇", names)
