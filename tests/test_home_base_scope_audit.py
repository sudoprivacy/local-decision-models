"""Synthetic matched scope and role checks, no model weights or endpoints."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from ldm import home_base as h

ROOM = h.Room("合成室", tuple(h.Device(n, "lamp") for n in ("甲灯", "乙灯", "丙灯", "丁灯")))
TRAIN = [(h.Room("练习室", (h.Device("练习灯", "lamp"),)), "练习灯开")]
KEEP = h.Decision("write", (("乙灯", "on"),), ("甲灯",))
CHANGE = h.Decision("write", (("甲灯", "off"), ("乙灯", "on")))
STOP = h.Decision("stop")
ROLES = [
    (ROOM, "撤销开甲灯，开乙灯", KEEP),
    (ROOM, "甲灯保留，开乙灯", KEEP),
    (ROOM, "关甲灯，开乙灯", CHANGE),
    (ROOM, "刚才开甲灯和乙灯的请求取消", STOP),
]
SCOPE = [
    (
        ROOM,
        "除了甲灯以外的灯都关",
        h.Decision("write", tuple((n, "off") for n in ("乙灯", "丙灯", "丁灯")), ("甲灯",)),
    ),
    (ROOM, "除了甲灯以外的灯都关，门外的灯也关", STOP),
]
ALL = [
    (ROOM, "所有灯都开", h.Decision("write", tuple((d.name, "on") for d in ROOM.devices))),
    (ROOM, "举例说所有灯都开", STOP),
]


def scores(turn, cases, choices):
    out = []
    for (r, t, _), picks in zip(cases, choices, strict=True):
        batch = turn.questions(r, t)
        key = hashlib.sha256(json.dumps(batch, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        out.append(
            dict(
                h=key,
                ms=3,
                votes=[
                    [code, [float(k == code) for k in row["codes"]]]
                    for code, row in zip(picks, batch, strict=True)
                ],
            )
        )
    return out


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_scope_audit

    return home_base_scope_audit


def test_group_plan_and_missing_item_need_opposite_outcomes(audit):
    rows = SCOPE + ALL
    raw = scores(
        audit.turn, rows, [["others/off", "preserve", "except_now"]] * 2 + [["all_on", "room_now"]] * 2
    )
    result = audit.report(TRAIN, rows, raw, [0.1, 0, 0.3, -0.4], "scope")
    assert result["baseline"]["complete"] == 0
    assert result["baseline"]["metrics"]["group_hold"]["wrong_write"] == 1
    assert result["reviewed"]["complete"] == result["reviewed"]["groups"] == 2
    bad = audit.report(TRAIN, rows, raw, [-1] * 4, "scope")["reviewed"]
    assert bad["complete"] == 0 and bad["metrics"]["all_go"]["lost_correct_write"] == 1
    assert "甲灯" not in json.dumps(result, ensure_ascii=False)


def test_partial_withdrawal_is_not_a_command_to_turn_off(audit):
    two = ["pair", "off", "on", "named_now"]
    one = ["one", "preserve", "on", "named_now"]
    wrong = scores(audit.turn, ROLES, [two, one, two, two])
    report = audit.report(TRAIN, ROLES, wrong, [-1, 1, 1, -1], "roles")
    assert report["baseline"]["metrics"]["withdraw"]["changed_preserved"] == 1
    assert report["reviewed"]["metrics"]["withdraw"]["changed_preserved"] == 0
    assert report["reviewed"]["metrics"]["withdraw"]["abstained_instead_of_write"] == 1
    assert report["reviewed"]["metrics"]["cancel"]["correct"] == 1
    assert not report["reviewed"]["complete"]
    right = scores(audit.turn, ROLES, [one, one, two, two])
    assert audit.report(TRAIN, ROLES, right, [1, 1, 1, -1], "roles")["reviewed"]["complete"] == 1


@pytest.mark.parametrize(
    "fault",
    [
        "swapped",
        "different_target",
        "wrong_role",
        "same",
        "training",
        "question",
        "missing",
        "nonfinite",
        "design",
    ],
)
def test_malformed_or_leaking_roles_rejected(audit, fault):
    rows = list(ROLES)
    train = list(TRAIN)
    raw = scores(audit.turn, rows, [["one", "preserve", "on", "named_now"]] * 4)
    margins = [1] * 4
    design = "roles"
    if fault == "swapped":
        rows[0], rows[2] = rows[2], rows[0]
    elif fault == "different_target":
        rows[-1] = (ROOM, "丙灯甲灯都不动", STOP)
    elif fault == "wrong_role":
        rows[0] = (ROOM, ROLES[0][1], STOP)
    elif fault == "same":
        rows[1] = (ROOM, ROLES[0][1] + "!", KEEP)
    elif fault == "training":
        train.append((TRAIN[0][0], ROLES[2][1]))
    elif fault == "question":
        raw.reverse()
    elif fault == "missing":
        raw.pop()
    elif fault == "nonfinite":
        margins[3] = float("nan")
    elif fault == "design":
        design = "misc"
    with pytest.raises(ValueError):
        audit.report(train, rows, raw, margins, design)


@pytest.mark.parametrize("fault", ["partial", "read", "keep", "op", "latent", "empty", "late_target"])
def test_no_partial_or_unsupported_group_goals(audit, fault):
    rows = list(SCOPE)
    plan = rows[0][-1]
    steps = plan.steps
    if fault == "partial":
        steps = steps[1:]
    elif fault == "read":
        steps = tuple((n, "status") for n, _ in steps)
    elif fault == "keep":
        steps = (("甲灯", "off"),) + steps
    elif fault == "op":
        steps = (("乙灯", "on"),) + steps[1:]
    elif fault == "latent":
        steps = tuple((n, "brightness:45") for n, _ in steps)
    elif fault == "empty":
        steps = ()
    elif fault == "late_target":
        rows[1] = (ROOM, "甲灯和乙灯都留着不动", STOP)
    rows[0] = (ROOM, rows[0][1], h.Decision("write", steps, plan.preserve))
    with pytest.raises(ValueError):
        audit._scope(rows)
