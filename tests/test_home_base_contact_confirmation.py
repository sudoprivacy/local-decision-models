"""Target support must never invent, swap or revive an operation."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
import torch


@pytest.fixture
def sample(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_contact_confirmation as app
    import home_base_scope_refine as fit

    h = app.paired.contacts.h
    room = h.Room("走廊", (h.Device("墙边", "panel", (1, 2)), h.Device("门口", "relay", (1, 2))))
    text = "接通门口第1路，断开墙边第2路，只要后面那个"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(3690)
        heads = tuple(fit.roles.RoleHead(tuple(sorted("零一二三四五六七八九"))).eval() for _ in range(5))
    return app, fit, room, text, heads


def dist(v):
    return tuple(0.25 if v is None else float(i == v) for i in range(4))


@pytest.mark.parametrize(
    ("target", "votes", "result"),
    [
        (1, (None, None, None), "unsupported"),
        (2, (1, None, None), "unsupported"),
        (1, (1, None, None), "supported"),
        (2, (2, None, 2), "supported"),
        (2, (2, 1, 1), "conflict"),
        (2, (2, 3, 3), "conflict"),
        (1, (0, 1, 0), "conflict"),
    ],
)
def test_exclusive_support(sample, target, votes, result):
    app, *_ = sample
    assert app.verdict(target, tuple(map(dist, votes))) == result


def test_invalid_scope_or_target(sample):
    app, *_ = sample
    scores = (dist(1), dist(1), dist(None))
    for target in (True, 3, 0):
        with pytest.raises(ValueError, match="invalid_single_target"):
            app.verdict(target, scores)
    with pytest.raises(ValueError, match="expected_three_roles"):
        app.verdict(1, scores[:2])
    with pytest.raises(ValueError, match="invalid_role_scores"):
        app.verdict(1, (*scores[:2], (1, 1, 0, 0)))


def test_non_interchangeable_reviewers(sample):
    app, _, _, _, heads = sample
    with pytest.raises(ValueError, match="repeated_contrast"):
        app.build(
            None,
            models={"scope": heads[:3]},
            contact_scope=heads[1:3],
            confirmation=(heads[3], deepcopy(heads[1])),
        )
    with pytest.raises(ValueError, match="expected_contact_scope"):
        app.build(None, models={"scope": heads[:3]}, confirmation=heads[3:])


@pytest.mark.parametrize(
    ("role", "verdict", "expected"),
    [(1, "conflict", "stop"), (2, "supported", "write"), (None, "unsupported", "stop")],
)
def test_existing_channel_or_whole_stop(sample, monkeypatch, role, verdict, expected):
    app, _, room, text, heads = sample
    record = dict(
        room=room.name,
        registered_rooms=[room.name],
        snapshot=dict(
            devices=[
                dict(label=d.name, product_type=k, state=dict(channel_power={"1": False, "2": True}))
                for d, k in zip(room.devices, (13, 7), strict=True)
            ]
        ),
        text=text,
    )
    before = deepcopy(record)
    original = dict(
        mode="advice",
        executed=False,
        route="write",
        steps=[dict(device="墙边", operation="open", channel=2)],
        preserve=["门口"],
        request_binding=app.paired.base.turn.binding(room, text),
    )
    calls = []

    def preview(source):
        calls.append("base")
        assert source == before
        return dict(
            record=app.sha(app.encoded(source)),
            trial=app.paired.SCOPE_VERSION,
            paired_contacts=True,
            plan=original,
            review_ms=0,
        )

    def predict(model, rows):
        calls.append("scope")
        assert model in (heads[0], *heads[3:]) and len(rows) == 1
        return [dist(role)]

    monkeypatch.setattr(app.paired, "build", lambda *args, **kwargs: preview)
    monkeypatch.setattr(app.numbers, "predict", predict)
    check = app.build(None, models={"scope": heads[:3]}, contact_scope=heads[1:3], confirmation=heads[3:])
    out = check(record)
    assert calls == ["base", "scope", "scope", "scope"]
    assert record == before and original["route"] == "write"
    assert out["target_check"] == verdict and out["plan"]["route"] == expected
    if expected == "write":
        assert out["plan"] == original
    else:
        assert out["plan"] == original | dict(route="stop", steps=[], preserve=[])
    original.update(route="stop", steps=[], preserve=[])
    calls.clear()
    assert check(record)["target_check"] == "outside" and calls == ["base"]


def test_two_actions_keep_their_original_review(sample):
    app, _, room, text, _ = sample
    plan = app.paired.contacts.h.Decision("write", (("门口", "close:1"), ("墙边", "open:2")))
    assert app._check(room, text, plan, ()) == "outside"


def training_rows(sample):
    app, _, room, text, _ = sample

    def rows(prefix):
        return [(app.numbers.encode(room, prefix + text + str(i)), i) for i in range(4)]

    return rows("计划甲"), rows("计划乙"), [rows("留出")[0][0].sequence.symbols]


@pytest.mark.parametrize("issue", ["duplicate", "leak", "classes", "position", "empty"])
def test_verify_training_inputs(sample, issue):
    _, fit, *_ = sample
    a, b, held = training_rows(sample)
    if issue == "duplicate":
        b[0] = a[0]
    if issue == "leak":
        held.append(b[2][0].sequence.symbols)
    if issue == "classes":
        b.pop()
    if issue == "position":
        b[0] = (replace(b[0][0], first=b[0][0].second), 0)
    if issue == "empty":
        held = []
    with pytest.raises(ValueError):
        fit._prepare(a, b, held)


def test_replay_fit_does_not_change_parent_or_rng(sample):
    _, fit, _, _, heads = sample
    a, b, held = training_rows(sample)
    parent = heads[1]
    original = deepcopy(parent.state_dict())
    state = torch.get_rng_state()
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        model, vocab = fit.refine(parent, a, b, held_symbols=held, seed=31, steps=2, size=4, seconds=30)
    finally:
        torch.set_num_threads(old_threads)
    assert not model.training and set(vocab) > set(parent.lookup)
    assert torch.equal(state, torch.get_rng_state())
    assert all(torch.equal(value, original[name]) for name, value in parent.state_dict().items())
