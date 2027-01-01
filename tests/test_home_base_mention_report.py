"""The mention diagnostics must measure private full outputs, not just model agreement."""

import importlib
import json
import sys
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import pytest

from ldm.mentor import nine_wire, pair_coverage, pair_review


@pytest.fixture
def batch(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    audit = importlib.import_module("home_base_mention_report")
    cases = [
        [2, "射灯调为60%，不要动筒灯", "射灯", "筒灯", "preserve"],
        [9, "筒灯呢，射灯调为60％", "射灯", "筒灯", "unknown"],
    ]
    records = []
    for idx, text, level, other, goal in cases:
        sides = {}
        for side, mode in (("old", "split"), ("new", "unclear")):
            fields = {n: "未提及" for n in nine_wire.LAMPS}
            fields.update(涉及设备=[level, other], 形式="立即调整" if goal == "preserve" else "不能并行执行")
            fields[level] = "设亮度"
            fields[other] = "保持" if goal == "preserve" else "不明"
            pins = {}
            prompts = audit._questions(mode)

            def send(prompt, source, schema, limit):
                for key, cols in [("scope", ["涉及设备", "形式"]), ("roles", list(nine_wire.LAMPS))]:
                    shape = dict(
                        type="object",
                        properties={k: schema["properties"][k] for k in cols},
                        required=cols,
                        additionalProperties=False,
                    )
                    raw = json.dumps(
                        [prompts[key.upper()], source, shape, limit], ensure_ascii=False
                    ).encode()
                    pins[key] = sha256(raw).hexdigest()
                return json.dumps(fields)

            pair_review._original(text, send, pair_review.PROMPT + pair_coverage.PAIR_CLARIFICATION)
            sides[side] = dict(fields=fields, pins=pins)
        records.append([idx, sides])
    return audit, cases, records


def test_buckets_are_independent_and_only_aggregates_leave(batch):
    audit, cases, records = batch
    a = records[0][1]["old"]["fields"]
    a["涉及设备"] = ["射灯"]
    a["灯带1"] = "不明"
    b = records[1][1]["old"]["fields"]
    b["筒灯"] = "打开"
    result = audit.summarize(cases, records, "split", "unclear")
    old, new = result["results"]["old"], result["results"]["new"]
    assert old["clear"]["scope"] == old["clear"]["other_absent"] == old["clear"]["all_correct"] == 0
    assert old["clear"]["both_roles"] == old["clear"]["preserve_omitted"] == 1
    assert old["ambiguous"]["guessed_action"] == old["ambiguous"]["timing"] == 1
    assert old["ambiguous"]["recognized_unknown"] == old["ambiguous"]["all_correct"] == 0
    assert new["clear"]["all_correct"] == new["ambiguous"]["all_correct"] == 1
    assert not any(name in json.dumps(result, ensure_ascii=False) for name in nine_wire.LAMPS)


@pytest.mark.parametrize(
    "fault",
    [
        "wrong_id",
        "duplicate",
        "reorder",
        "changed",
        "missing",
        "reword",
        "prompt",
        "scope",
        "impossible",
        "cross",
        "extra",
        "nested",
        "bad_type",
    ],
)
def test_cannot_replay_a_different_question_or_drop_a_row(batch, fault):
    audit, cases, records = batch
    first = records[0][1]["old"]
    if fault == "wrong_id":
        records[0][0] = False
    elif fault == "duplicate":
        cases.append(deepcopy(cases[0]))
        records.append(deepcopy(records[0]))
    elif fault == "reorder":
        records.reverse()
    elif fault == "changed":
        cases[0][1] += "。"
    elif fault == "missing":
        records.pop()
    elif fault == "reword":
        first["pins"]["roles"] = "1" * 64
    elif fault == "prompt":
        first["pins"]["scope"] = records[0][1]["new"]["pins"]["scope"]
    elif fault == "scope":
        del first["fields"]["形式"]
    elif fault == "impossible":
        first["fields"]["射灯"] = "蓝色"
    elif fault == "cross":
        first["fields"]["涉及设备"] = None
    elif fault == "extra":
        first["fields"]["壁灯"] = "未提及"
    elif fault == "nested":
        first["fields"]["涉及设备"] = [["筒灯"]]
    elif fault == "bad_type":
        cases[0][2] = "冰箱"
    with pytest.raises(ValueError):
        audit.summarize(cases, records, "split", "unclear")


def test_cli_checks_files_and_never_echoes_contents(batch, tmp_path, monkeypatch, capsys):
    audit, cases, records = batch
    argv = ["report", "--before", "split", "--after", "unclear"]
    for name, content in [("cases", json.dumps(cases)), ("records", "\n".join(map(json.dumps, records)))]:
        path = tmp_path / name
        path.write_bytes(content.encode())
        argv.extend(["--" + name, str(path), "--" + name + "-sha256", sha256(content.encode()).hexdigest()])
    monkeypatch.setattr(sys, "argv", argv)
    audit.main()
    assert json.loads(capsys.readouterr().out)["schema"] == "home.synthetic.mentions.v1"
    path.write_bytes("changed".encode())
    with pytest.raises(SystemExit) as err:
        audit.main()
    assert err.value.code == 2
    assert "射灯" not in capsys.readouterr().err
