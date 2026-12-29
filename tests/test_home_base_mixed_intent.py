"""Fictional rooms, synthetic probabilities and no network calls."""

from copy import deepcopy
from pathlib import Path

import pytest

from ldm import home_base as h

BOTH = ("pair", "brightness:40", "fully_open", "named_now")
MISS = ("one", "brightness:40", "fully_open", "named_now")
HOLD = ("stop", "stop", "stop", "hold")
ASK = "落地灯调到40%，纱帘完全拉开"


@pytest.fixture
def scenario(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_mixed_intent as m

    room = h.Room(
        "样板间",
        (
            h.Device("落地灯", "lamp"),
            h.Device("纱帘", "curtain"),
            h.Device("壁灯", "lamp"),
            h.Device("门磁", "sensor"),
        ),
    )
    return m, room


def probe(m, room, text, labels, changed):
    batch = m.questions(room, text) if changed else m.turn.questions(room, text)
    calls = []

    def score(payload):
        calls.append(payload)
        return [
            [float(code == answer) for code in q["codes"]] for q, answer in zip(batch, labels, strict=True)
        ], 4

    if changed:
        trace = m.probe(room, text, score)
    else:
        trace = m.score_batch(batch, score, turn_review=True)
    assert len(calls) == 1 and len(calls[0]) == 4
    assert all(state["用户原话"] == text for state, _ in calls[0])
    return trace


def test_scope_only(scenario):
    m, room = scenario
    before = m.turn.questions(room, ASK)
    changed = m.questions(room, ASK)
    assert before[0]["question"]["question"] != changed[0]["question"]["question"]
    changed[0]["question"]["question"] = before[0]["question"]["question"]
    assert before == changed
    assert m.eligible(room, "不要执行，改写这句话：" + ASK)


@pytest.mark.parametrize("text", ["壁灯和落地灯打开", "打开落地灯", "落地灯和门磁", "壁灯和" + ASK])
def test_reject_irrelevant_request(scenario, text):
    m, room = scenario
    with pytest.raises(ValueError, match="expected_two_actuator_kinds"):
        m.questions(room, text)


def test_report_both_gains_and_new_unwanted_write(scenario):
    m, room = scenario
    rows = []
    for text, old in [(ASK, MISS), ("请翻译：" + ASK, HOLD)]:
        expected = m.turn.resolve(room, text, BOTH if text == ASK else HOLD)
        rows.append(
            (
                room,
                text,
                expected,
                (room.name,),
                probe(m, room, text, old, False),
                probe(m, room, text, BOTH, True),
            )
        )
    stats = m.audit(rows, variant=True)
    assert stats["raw.total"] == stats["checked.total"]
    assert stats["checked.total"]["fixed"] == stats["checked.total"]["regressed"] == 1
    assert (
        stats["checked.stop"]["new_write_errors"] == stats["checked.stop"]["candidate_unexpected_write"] == 1
    )
    with pytest.raises(ValueError, match="duplicate_intent_case"):
        m.audit(rows + rows, variant=True)
    with pytest.raises(ValueError, match="empty_intent_audit"):
        m.audit([], variant=False)


@pytest.mark.parametrize("field", ["binding", "schema", "votes", "h", "ms", "other_request", "other_arm"])
def test_trace_binding_and_reconstruction(scenario, field):
    m, room = scenario
    trace = deepcopy(probe(m, room, ASK, BOTH, True))
    t = ASK
    if field == "votes":
        trace["result"]["votes"][0][0] = "one"
    elif field == "ms":
        trace["result"]["ms"] = True
    elif field == "h":
        trace["result"]["h"] = "bad"
    elif field == "other_request":
        t = "请替我" + ASK
    elif field != "other_arm":
        trace[field] = "bad"
    with pytest.raises(ValueError):
        m._rebuild(room, t, trace, field != "other_arm")


def test_frozen_local_room_limit_applies_to_both_models(scenario):
    m, room = scenario
    t = "隔壁厅的" + ASK
    raw = probe(m, room, t, BOTH, False)
    names = (room.name, "隔壁厅")
    stop = h.Decision("stop")
    stats = m.audit([(room, t, stop, names, raw, raw)], variant=False)
    assert stats["raw.total"]["persistent_write_errors"] == 1
    assert stats["checked.total"]["candidate_exact"] == 1
    with pytest.raises(ValueError, match="inconsistent_protocol_answer"):
        m.audit([(room, t, m.turn.resolve(room, t, BOTH), names, raw, raw)], variant=False)
