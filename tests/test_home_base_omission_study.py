from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from ldm.home_base import Device, Room

ROOM = Room("测试间", tuple(Device(n, "lamp") for n in ("甲灯", "乙灯", "丙灯")))
TEXT = "甲灯不用动，打开乙灯"
EXAMPLES = [("甲灯乙灯都打开", 0), ("甲灯别开，只开乙灯", 1), ("甲灯改为乙灯", 2), ("甲灯乙灯全取消", 3)]


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_omission_study

    return home_base_omission_study


def test_only_four_classes_and_two_lamps(study):
    assert [y for _, y in study.corpus(ROOM, EXAMPLES, [TEXT])] == list(range(4))
    with pytest.raises(ValueError, match="two_lamps"):
        study.corpus(ROOM, EXAMPLES, ["只开甲灯"])
    with pytest.raises(ValueError, match="missing_omission_class"):
        study.corpus(ROOM, EXAMPLES[:-1] + [("保持甲灯乙灯", 1)], [TEXT])
    with pytest.raises(ValueError, match="invalid_omission_split"):
        study.corpus(ROOM, EXAMPLES, [])


@pytest.mark.parametrize("label", [-1, 4, True, 0.0, None])
def test_invalid_class(study, label):
    with pytest.raises(ValueError, match="invalid_omission_label"):
        study.corpus(ROOM, EXAMPLES + [("打开甲灯和乙灯", label)], [TEXT])


@pytest.mark.parametrize("changed", ["甲灯乙灯都打开", "丙灯甲灯都打开", "甲灯丙灯都打开！"])
def test_held_family_disjoint_even_if_names_change(study, changed):
    with pytest.raises(ValueError, match="repeated_omission_input"):
        study.corpus(ROOM, EXAMPLES, [changed])
    with pytest.raises(ValueError, match="repeated_omission_input"):
        study.corpus(ROOM, EXAMPLES + [(changed, 0)], [TEXT])


def fixture(study, codes=("one", "off", "on", "named_now")):
    row = study.layout.identify(ROOM, TEXT)
    questions = study.layout.audit.final_state_questions(ROOM, TEXT)
    values = []
    for q, code in zip(questions, codes, strict=True):
        assert code in q["codes"]
        values.append([float(code == option) for option in q["codes"]])
    v = study.layout.roles.Votes(row.binding, 0.5, 0.7, -0.8, (-0.4, 0.6))
    readout = study.scope.role.Readout(row.binding, (v,) * 3)
    dual = study.scope.dual.Opinion(row.binding, -0.5, -0.2, 0.2)
    return (values, 8), readout, dual


@pytest.mark.parametrize("opinion", [None, 0, 1, 2, 3])
def test_select_requires_three_keep_votes(study, monkeypatch, opinion):
    raw, readout, dual = fixture(study)
    before = deepcopy(raw)
    monkeypatch.setattr(study, "opinions", lambda *_: (1, opinion, 1))
    assert study.select((), ROOM, TEXT, raw, readout, dual) is (opinion == 1)
    assert before == raw
    assert not study.select((), ROOM, TEXT, raw, readout, replace(dual, first=1.0))
    with pytest.raises(ValueError):
        study.select((), ROOM, TEXT, raw, readout, replace(dual, binding="f" * 64))


@pytest.mark.parametrize(
    "codes",
    [
        ("pair", "on", "on", "named_now"),
        ("one", "off", "off", "named_now"),
        ("one", "off", "on", "defer"),
        ("one", "off", "on", "hold"),
    ],
)
def test_other_turns_never_select_specialist(study, codes):
    assert not study.select((), ROOM, TEXT, *fixture(study, codes))


def test_default_panel_and_independent_intent(study, monkeypatch):
    import home_base_room_trial as trial

    original = tuple(study.edits.roles.RoleHead(()).eval() for _ in range(3))
    extra = tuple(study.edits.roles.RoleHead(()).eval() for _ in range(3))
    for i, m in enumerate(original + extra):
        m.withdrawal_version = study.edits.KIND_VERSION
        m.withdrawal_design = f"{i:064x}"
    data = {f"kind{i}": m for i, m in enumerate(original)}
    data.update({f"order{i}": i for i in range(3)})
    monkeypatch.setattr(trial.intent, "annotate", lambda kind, order: (kind, order))
    _, annotation = trial._checks(data)
    assert annotation == (original, (0, 1, 2))
    _, second = trial._checks(dict(data, power_omission=extra))
    assert second == annotation
    with pytest.raises(ValueError, match="reused_omission_reviewer"):
        trial._checks(dict(data, power_omission=(original[0], *extra[1:])))
    with pytest.raises(ValueError, match="duplicate_withdrawal"):
        trial._checks(dict(data, power_omission=(extra[0],) * 3))
    with pytest.raises(ValueError, match="expected_withdrawal"):
        trial._checks(dict(data, power_omission=()))


def two_power_plan():
    return dict(
        schema="home.turn.experiment.v1",
        mode="advice",
        executed=False,
        inference_ms=400,
        preserve=[],
        request_binding="9" * 64,
        route="write",
        steps=[dict(device="甲灯", operation="on"), dict(device="乙灯", operation="off")],
    )


@pytest.mark.parametrize(
    "votes,expected",
    [
        ((2, 2, None), True),
        ((1, 2, 2), True),
        ((2, 2, 2), True),
        ((2, None, 2), True),
        ((0, 1, 2), False),
        ((None, None, None), False),
        ((3, 3, 3), False),
        ((2, 3, 3), False),
    ],
)
def test_two_power_retraction_opinions_only_measure_risk(study, votes, expected):
    plan = two_power_plan()
    before = deepcopy(plan)
    assert study.would_withhold(plan, votes) is expected
    assert plan == before


@pytest.mark.parametrize("votes", [(2,), [False, 2, 2], [2, 2, 2.0], (2, 4, 2), (None, -1, 2), None])
def test_two_power_retraction_requires_all_three_opinions(study, votes):
    with pytest.raises(ValueError, match="invalid_edit_opinions"):
        study.would_withhold(two_power_plan(), votes)


def test_two_power_retraction_never_changes_other_routes(study):
    original = two_power_plan()
    for change in [
        dict(preserve=["丙灯"]),
        dict(steps=original["steps"][:1]),
        dict(steps=[original["steps"][0], dict(device="乙灯", operation="brightness", value=30)]),
        dict(steps=[], route="mentor"),
        dict(steps=[], route="stop"),
        dict(steps=[dict(device="甲灯", operation="status")], route="read"),
    ]:
        assert not study.would_withhold(original | change, (2, 2, 2))
    with pytest.raises(ValueError):
        study.would_withhold(dict(original, executed=True), (2, 2, 2))
