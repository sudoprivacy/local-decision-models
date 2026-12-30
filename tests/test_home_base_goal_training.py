"""Offline checks for keeping supervised choices and device questions in sync."""

import json
from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def example(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_goal_training as m

    def row(text, *labels):
        return dict(room="合成", text=text, labels=list(labels))

    return m, dict(
        rooms=[
            dict(name="合成", devices=[dict(name=n, kind="lamp") for n in ("甲灯", "乙灯", "丙灯")]),
            dict(name="未见", devices=[dict(name="丁灯", kind="lamp")]),
        ],
        train=[
            row("乙灯打开，甲灯别改", "one", "on", "preserve"),
            row("甲灯关，乙灯要亮", "pair", "off", "on"),
            row("甲灯调到45%，乙灯开", "pair", "brightness:45", "on"),
            row("甲灯和乙灯的用法", "stop", "stop", "stop"),
            row("过会儿开甲灯和乙灯", "mentor", "stop", "stop"),
            row("打开丙灯", "one", "on"),
            row("查下丙灯电源", "read", "status"),
            row("告诉我有啥设备", "inventory"),
        ],
        held=[dict(room="未见", text="丁灯亮着么", labels=["read", "status"])],
    )


def test_matches_actual_replay_with_all_labels_and_order_preserved(example):
    m, data = example
    from home_base_train import training_data

    original = deepcopy(data)
    (a, design), (b, variant) = m.prepare(data, 10)
    assert data == original
    assert (a, design) == m.prep.prepare(data, 10, **m.FLAGS)
    assert variant["lamp_options"]["original_manifest"] == m.prep.sha(m.prep.encoded(design))
    assert variant["lamp_options"]["original_train"] == m.prep.sha(a["train.jsonl"])
    assert variant["lamp_options"]["device_rows"] == 6
    assert b["held.private.json"] == a["held.private.json"]
    assert b["answers.private.json"] == a["answers.private.json"]
    room = m.prep.catalog(data["rooms"])["合成"]
    changed = 0
    for x, y in zip(a["train.jsonl"].splitlines(), b["train.jsonl"].splitlines(), strict=True):
        if x == y:
            continue
        old, new = json.loads(x), json.loads(y)
        assert old["state"] == new["state"]
        state = json.loads(new["state"])
        question = next(
            q for q in m.audit.final_state_questions(room, state["用户原话"]) if q["state"] == state
        )
        assert new["questions"] == [question["question"] | {"gold": old["questions"][0]["gold"]}]
        changed += 1
    assert changed == 6
    for files, spec in ((a, design), (b, variant)):
        raw = m.prep.encoded(spec)
        assert training_data(raw, m.prep.sha(raw), files["train.jsonl"], **m.FLAGS) == 6
    raw = m.prep.encoded(variant)
    with pytest.raises(ValueError, match="incorrect_training_input"):
        training_data(raw, m.prep.sha(raw), a["train.jsonl"], **m.FLAGS)


def test_no_claim_of_alignment_for_non_pairs(example):
    m, data = example
    data["train"] = data["train"][3:]
    with pytest.raises(ValueError, match="no_paired"):
        m.prepare(data, 1)


def test_reject_train_test_overlap_before_transform(example):
    m, data = example
    data["held"][0] = data["train"][0]
    with pytest.raises(ValueError, match="overlap"):
        m.prepare(data, 1)


@pytest.mark.parametrize("problem", ["order", "target", "scope", "wrong_option", "prompt"])
def test_prohibit_unrelated_question_changes(example, monkeypatch, problem):
    m, data = example
    valid = m.audit.final_state_questions

    def tampered(room, text):
        rows = valid(room, text)
        if problem == "order":
            rows[1]["codes"].reverse()
        elif problem == "target":
            rows[1]["state"]["指定对象"] = "丙灯"
        elif problem == "scope":
            rows[0]["question"]["options"][0] = "扩大范围"
        elif problem == "wrong_option":
            rows[1]["question"]["options"][0] = "别的选项"
        else:
            rows[1]["question"]["question"] = "别的问题"
        return rows

    monkeypatch.setattr(m.audit, "final_state_questions", tampered)
    with pytest.raises(ValueError, match="unexpected_"):
        m.prepare(data, 1)
