"""Synthetic contracts for the offline positional reading. No model or gateway."""

from pathlib import Path

import pytest
import torch


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_lamp_events as e

    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield e
    finally:
        torch.set_num_threads(before)


def dataset(e):
    h = e.seq.home
    room = h.Room("对照", (h.Device("灯10", "lamp"), h.Device("灯1", "lamp")))
    rows = [
        (f"灯10与灯1，{role} {action}", e.Reading(role, action))
        for role in e.ROLES
        for action in ((None,) if role == "other" else e.POWER)
    ]
    features = torch.eye(len(rows))[:, None, None, :].expand(-1, 3, 3, -1).clone()
    kit = "a" * 64
    opts = dict(
        kit=kit,
        training=e.training_pin(room, rows, kit),
        observed=[e.sha(e.encoded(text)) for text, _ in rows],
        held=["灯1和灯10都别管"],
    )
    return room, rows, features, opts


@pytest.mark.parametrize(
    "role,agrees",
    [("direct", "on"), ("first", "on"), ("last", "off"), ("both", None), ("withdraw", None), ("other", None)],
)
def test_only_veto(api, role, agrees):
    reading = api.Reading(role, "on" if role != "other" else None)
    for op in api.POWER:
        d = api.seq.Draft("single", "灯1", "灯10", (op,))
        original = api.seq.Comparison(d, d, d)
        result = api.veto(original, reading)
        if op == agrees:
            assert result is original
        else:
            assert result.agreed.kind == "uncertain" and not result.agreed.states
        assert original.agreed is d
        split = api.seq.Comparison(d, api.seq.Draft("other"), None)
        assert api.veto(split, reading) is split
        with pytest.raises(ValueError, match="inconsistent"):
            api.veto(api.seq.Comparison(d, d, None), reading)


def test_learn_synthetic_positions(api):
    room, rows, x, opts = dataset(api)
    study = api.fit(room, rows, x, **opts)
    infer = dict(kit=opts["kit"], observed=opts["observed"])
    t = [s for s, _ in rows]
    assert study.predict(room, t, x, **infer) == [r for _, r in rows]
    with pytest.raises(ValueError, match="observations"):
        study.predict(room, t[::-1], x, **infer)
    with pytest.raises(ValueError, match="misaligned"):
        study.predict(room, t, x[:-1], **infer)
    with pytest.raises(ValueError, match="two_lamps"):
        study.predict(api.seq.home.Room("空", room.devices[:1]), t, x, **infer)


def test_bind_labels_and_split(api):
    room, rows, x, opts = dataset(api)
    for changes, reason in [
        (dict(held=["灯1与灯10，direct on！"]), "shared_intent"),
        (dict(observed=opts["observed"][::-1]), "observations"),
        (dict(training="b" * 64), "training"),
    ]:
        with pytest.raises(ValueError, match=reason):
            api.fit(room, rows, x, **(opts | changes))
    with pytest.raises(ValueError, match="training"):
        api.fit(room, rows[:-1] + [(rows[-1][0], api.Reading("first", "on"))], x, **opts)
    with pytest.raises(ValueError, match="example"):
        api.training_pin(room, rows + rows, opts["kit"])
    for role, first in (("unknown", "on"), ("other", "off"), ("both", None), ("first", "later")):
        with pytest.raises(ValueError, match="reading"):
            api.Reading(role, first)
