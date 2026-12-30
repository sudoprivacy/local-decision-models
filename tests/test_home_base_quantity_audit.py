"""Receipt checks use synthetic plans and synthetic rooms only."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from ldm import home_base as h


@pytest.fixture
def sample(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_quantity_audit as a

    p = a.preview
    t = "顶灯亮度调到百分之八十，台灯保持原样"
    r = dict(
        text=t,
        room="室内",
        registered_rooms=["室内"],
        snapshot=dict(devices=[dict(label=d, product_type=3, state={}) for d in ("顶灯", "台灯")]),
    )
    room = p._input(r)
    digest = a.sha(a.encoded(r))
    original = p.turn.binding(room, t)
    base = dict(
        trial=a.coverage.PREVIEW_VERSION,
        record=digest,
        explicit_preserve=[],
        withdrawn=[],
        plan=dict(
            schema=p.turn.VERSION,
            mode="advice",
            executed=False,
            request_binding=original,
            route="stop",
            steps=[],
            preserve=[],
        ),
    )
    args = p.amounts(room, t)
    rows, _ = p._questions(room, t, args)
    score = a.sha(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode())
    inner = p.turn.binding(room, args.text)
    binding = a.sha(a.encoded([p.VERSION, digest, score, inner, args.bindings]))
    new = deepcopy(base)
    new.update(trial=p.VERSION, score_binding=score, review_binding=inner, explicit_preserve=["台灯"])
    new["plan"].update(
        request_binding=binding,
        route="write",
        preserve=["台灯"],
        steps=[dict(device="顶灯", operation="brightness", value=80)],
    )
    goal = h.Decision("write", (("顶灯", "brightness:80"),), ("台灯",))
    return a, a.coverage.Sample(r, goal, base, new, "plan")


def test_verified_upgrade_and_repeats(sample):
    a, row = sample
    assert a.checked(row.record, row.candidate) == row.expected
    stats = a.audit([row, deepcopy(row)])
    assert stats["unique"] == stats["repeated"] == 1
    assert stats["paired"] == dict(improved=1, regressed=0, new_wrong_action=0)
    assert stats["reference"]["stopped"] == stats["candidate"]["exact"] == 1
    assert "顶灯" not in str(stats)
    with pytest.raises(ValueError, match="full_plan"):
        a.audit([a.coverage.Sample(row.record, row.expected, row.reference, row.candidate)])
    with pytest.raises(ValueError, match="conflicting"):
        a.audit(
            [row, a.coverage.Sample(row.record, h.Decision("stop"), row.reference, row.candidate, "plan")]
        )


@pytest.mark.parametrize(
    "key", ["trial", "score_binding", "record", "review_binding", "withdrawn", "explicit_preserve"]
)
def test_reject_mixed_identity_or_protection(sample, key):
    a, row = sample
    row.candidate[key] = "other"
    with pytest.raises(ValueError):
        a.checked(row.record, row.candidate)


@pytest.mark.parametrize(
    "case", ["moved", "level", "lost", "actuated", "schema", "rebound", "input", "objection"]
)
def test_reject_changed_values_or_actuation(sample, case):
    a, row = sample
    plan = row.candidate["plan"]
    if case == "moved":
        plan["steps"][0]["device"] = "台灯"
        plan["preserve"] = ["顶灯"]
        row.candidate["explicit_preserve"] = ["顶灯"]
    if case == "level":
        plan["steps"][0]["value"] = 40
    if case == "lost":
        plan["steps"] = [dict(device="顶灯", operation="on")]
    if case == "actuated":
        plan["executed"] = True
    if case == "schema":
        plan["schema"] = "other"
    if case == "rebound":
        plan["request_binding"] = row.candidate["review_binding"]
    if case == "input":
        row.record["text"] += "。"
    if case == "objection":
        plan["abstained"] = "conflict"
    with pytest.raises(ValueError):
        a.checked(row.record, row.candidate)
