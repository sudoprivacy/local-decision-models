"""The second lamp can only lose a conflicting power role before full review."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from ldm.home_base import Device, Room

ROOM = Room("测试间", (Device("甲灯", "lamp"), Device("乙灯", "lamp"), Device("丙灯", "lamp")))
TEXT = "把甲灯点亮，乙灯就别开了"


@pytest.fixture
def scorer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_conditional_role

    return home_base_conditional_role


def bind(scorer, *, target=0, op="on", codes=None):
    item = scorer.layout.identify(ROOM, TEXT)
    rows = scorer.layout.audit.final_state_questions(ROOM, TEXT)
    batch = scorer.layout.pair._context([(r["state"], r["question"]) for r in rows], ROOM, TEXT)
    codes = codes or ["one", op, op, "named_now"]
    values = []
    for code, row in zip(codes, rows, strict=True):
        assert code in row["codes"]
        n = len(row["codes"])
        values.append([0.96 if c == code else 0.04 / (n - 1) for c in row["codes"]])
    pos = 0.7 if target == 0 else -0.7
    vote = scorer.layout.roles.Votes(item.binding, 0.6, 0.8 if op == "on" else -0.8, pos, (pos, -pos))
    return batch, (values, 12), scorer.Readout(item.binding, (vote,) * 3)


@pytest.mark.parametrize("target", [0, 1])
@pytest.mark.parametrize("op", ["on", "off"])
@pytest.mark.parametrize("other", ["on", "off"])
def test_only_excluded_row_changes(scorer, target, op, other):
    codes = ["one", op, op, "named_now"]
    exclude = 2 - target
    codes[exclude] = other
    batch, raw, readout = bind(scorer, target=target, op=op, codes=codes)
    before = deepcopy((batch, raw))
    (values, elapsed), index = scorer.predict(ROOM, TEXT, batch, raw, readout)
    assert before == (batch, raw)
    assert elapsed == raw[1] and index == exclude
    assert [i for i in range(4) if raw[0][i] != values[i]] == [exclude]
    x, y = raw[0][exclude], values[exclude]
    assert x[0] == y[0] and x[-1] == y[-1] and x[1] / x[2] == pytest.approx(y[1] / y[2])
    assert sum(y) == pytest.approx(1)
    assert 0 < y[1] < y[3] < 1 and 0 < y[2] < y[3]
    # Derive an independent draft. The component itself cannot authorize any plan.
    rows = scorer.layout.audit.final_state_questions(ROOM, TEXT)
    vote = scorer.score_batch(rows, lambda _: (values, elapsed), turn_review=True)
    assert [v[0] for v in vote["votes"]] == ["preserve" if i == exclude else c for i, c in enumerate(codes)]


@pytest.mark.parametrize(
    "slot,code",
    [
        (0, "pair"),
        (0, "stop"),
        (0, "mentor"),
        (0, "others/on"),
        (0, "read"),
        (1, "off"),
        (1, "stop"),
        (1, "preserve"),
        (2, "preserve"),
        (2, "stop"),
        (2, "status"),
        (3, "hold"),
        (3, "room_now"),
        (3, "observe"),
        (3, "defer"),
    ],
)
def test_no_change_to_other_requests(scorer, slot, code):
    codes = ["one", "on", "off", "named_now"]
    codes[slot] = code
    batch, raw, readout = bind(scorer, codes=codes)
    result, index = scorer.predict(ROOM, TEXT, batch, raw, readout)
    assert result is raw and index is None


@pytest.mark.parametrize("fault", ["tie", "stop_wins", "ineligible", "power", "position", "member"])
def test_no_ambiguity_promotion(scorer, fault):
    batch, raw, r = bind(scorer)
    v = r.faces[0]
    if fault == "tie":
        raw[0][2] = [0.0, 0.5, 0.5, 0.0, 0.0]
    elif fault == "stop_wins":
        raw[0][2] = [0.0, 0.51, 0.0, 0.0, 0.49]
    elif fault == "member":
        r = replace(r, faces=(replace(v, members=(0.1, 0.1)),) * 3)
    else:
        key = "eligible" if fault == "ineligible" else fault
        r = replace(r, faces=(v, replace(v, **{key: -1.0}), v))
    result, index = scorer.predict(ROOM, TEXT, batch, raw, r)
    assert result is raw and index is None


@pytest.mark.parametrize(
    "fault", ["request", "order", "binding", "voice", "member", "missing", "nan", "malformed", "raw"]
)
def test_fail_closed_on_incompatible_data(scorer, fault):
    batch, raw, r = bind(scorer)
    v = r.faces[0]
    text = TEXT
    if fault == "request":
        text += "。"
    elif fault == "order":
        batch[1], batch[2] = batch[2], batch[1]
    elif fault == "binding":
        r = replace(r, binding="a" * 64)
    elif fault == "voice":
        r = replace(r, faces=(v, v, replace(v, binding="b" * 64)))
    elif fault == "member":
        r = replace(r, faces=(v, v, replace(v, members=(0.6, -0.1))))
    elif fault == "missing":
        r = replace(r, faces=(v, v))
    elif fault == "nan":
        r = replace(r, faces=(v, v, replace(v, eligible=float("nan"))))
    elif fault == "malformed":
        r = replace(r, faces=(v, v, replace(v, position=None, members=())))
    elif fault == "raw":
        raw[0][1][1] = 1.1
    with pytest.raises(ValueError):
        scorer.predict(ROOM, text, batch, raw, r)
