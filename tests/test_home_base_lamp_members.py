from dataclasses import replace

import home_base_lamp_members as members
import pytest
import torch

from ldm import home_base as home

p = members.plans
ROOM = home.Room("东阁", (home.Device("柜灯", "lamp"), home.Device("顶灯", "lamp")))
TEXT = "关柜灯，再开顶灯"
FRAME = p.frames.identify(ROOM, TEXT)
HELD = (FRAME,)
PARENT = "d" * 64
SOURCE = "e" * 64
SAMPLES = (
    ("off", "on"),
    ("preserve", "on"),
    ("off", "preserve"),
    ("on", "off"),
    ("on", "on"),
    ("off", "off"),
)
TRAIN = tuple(
    p.Example(p.frames.identify(ROOM, f"柜灯顶灯案例{i}"), "write", roles) for i, roles in enumerate(SAMPLES)
)
KEY = members.freeze(TRAIN, HELD, parent=PARENT)


@pytest.fixture(scope="module")
def fit():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        vectors = []
        for i, e in enumerate(TRAIN):
            a = torch.eye(len(TRAIN))[i]
            left, right = (torch.eye(len(TRAIN))[members.ROLES.index(x)] for x in e.roles)
            vectors.append((e.frame.binding, torch.stack((a, left, right, a))))
        model = members.train(TRAIN, HELD, tuple(vectors), parent=PARENT, contract=KEY)
        yield model, tuple(vectors)
    finally:
        torch.set_num_threads(previous)


def test_learning_and_rebinding(fit):
    model, vectors = fit
    frames = tuple(e.frame for e in TRAIN)
    rows = members.predict(model, frames, vectors, contract=KEY)
    assert tuple(row[2] for row in rows) == SAMPLES
    assert tuple(row[3] for row in rows) == SAMPLES
    for row, frame, vector in zip(rows, frames, vectors, strict=True):
        assert members.predict(model, (frame,), (vector,), contract=KEY) == (row,)
    with pytest.raises(ValueError):
        members.predict(model, frames, vectors[::-1], contract=KEY)
    with pytest.raises(ValueError):
        members.predict(model, frames, vectors, contract=PARENT)
    with pytest.raises(ValueError):
        members.train(TRAIN, HELD, vectors, parent=PARENT, contract=SOURCE)


def test_scope_and_action_conflicts_never_narrow_the_request():
    roles = ("off", "on")
    row = (FRAME.binding, KEY, roles, ("preserve", "on"))
    for route, flat, joint in [
        ("pair", "write", "stop"),
        ("one", "stop", "write"),
        ("mentor", "mentor", "mentor"),
        ("stop", "stop", "stop"),
        ("read", "stop", "stop"),
        (None, "stop", "stop"),
    ]:
        proposal = p.Prediction(FRAME.binding, SOURCE, route, roles)
        for arm, expected in (("flat", flat), ("separate", joint)):
            _, plan = members.compare(
                ROOM, TEXT, proposal, row, variant=arm, route_contract=SOURCE, member_contract=KEY
            )
            assert plan.route == expected
            if arm == "separate" and expected == "write":
                assert plan.steps == (("顶灯", "on"),)
                assert plan.preserve == ("柜灯",)


@pytest.mark.parametrize("mask", ["first", "second", "both", None])
def test_no_evidence_for_active_lamp(mask):
    assert None in members._combine(mask, None, None)


def test_reject_movement_of_decision_or_output():
    frame = p.frames.identify(ROOM, "柜灯调至65%，顶灯关闭")
    assert not members.supports(frame)
    with pytest.raises(ValueError):
        members.freeze(TRAIN, (TRAIN[1].frame,), parent=PARENT)
    with pytest.raises(ValueError):
        members.freeze((replace(TRAIN[0], roles=("preserve", "preserve")), *TRAIN[1:]), HELD, parent=PARENT)
    proposal = p.Prediction(FRAME.binding, SOURCE, "pair", SAMPLES[0])
    for record in [
        (FRAME.binding, PARENT, SAMPLES[1], SAMPLES[0]),
        (frame.binding, KEY, SAMPLES[0], SAMPLES[0]),
        (FRAME.binding, KEY, ("off", "status"), SAMPLES[0]),
    ]:
        with pytest.raises(ValueError):
            members.compare(
                ROOM, TEXT, proposal, record, variant="flat", route_contract=SOURCE, member_contract=KEY
            )
