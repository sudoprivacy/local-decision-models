"""Synthetic-only checks for the offline ordered lamp comparison."""

from pathlib import Path

import pytest
import torch


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_lamp_sequence as s

    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield s
    finally:
        torch.set_num_threads(before)


def catalog(api):
    return api.home.Room(
        "合成",
        (api.home.Device("灯1", "lamp"), api.home.Device("灯10", "lamp"), api.home.Device("幕布", "curtain")),
    )


def dataset(api):
    room = catalog(api)
    names = ("灯10", "灯1")
    examples = []
    for kind in ("uncertain", "withdrawn"):
        examples.append((f"灯10与灯1：{kind}", api.Draft(kind)))
    for i in range(2):
        for j, states in enumerate(api.DIRECTIONS):
            kind = "ordered" if len(states) > 1 else "single"
            examples.append((f"灯10与灯1：{i}条目{j}", api.Draft(kind, names[i], names[1 - i], states)))
    # Independent axes make every class distinguishable without a tokenizer.
    x = torch.eye(10).reshape(10, 1, 1, 10).expand(10, 3, 3, 10).clone()
    keys = [api.sha(api.encoded(t)) for t, d in examples]
    kit = "c" * 64
    kwargs = dict(
        kit=kit, observed=keys, held=["开灯10，灯1别动"], training=api.training_pin(room, examples, kit)
    )
    return room, examples, x, kwargs


def test_bind_full_order_and_refuse_to_relabel(api):
    room, examples, x, opts = dataset(api)
    assert api._names(room, "灯10，先开灯10，再关掉它。灯1保持") == ("灯10", "灯1")
    assert api._names(room, "灯1照旧，灯10改一下") == ("灯1", "灯10")
    for text in ("灯10", "灯1和幕布", "灯10、灯1和幕布"):
        with pytest.raises(ValueError, match="two_lamps"):
            api._names(room, text)
    text, original = examples[-1]
    swapped = api.Draft("ordered", original.target, original.preserve, original.states[::-1])
    assert api.training_pin(room, examples[:-1] + [(text, swapped)], opts["kit"]) != opts["training"]
    for draft in [api.Draft("single", "灯10", "其他", ("on",)), object()]:
        with pytest.raises(ValueError):
            api.training_pin(room, examples[:-1] + [(text, draft)], opts["kit"])
    with pytest.raises(ValueError, match="duplicate"):
        api.training_pin(room, examples * 2, opts["kit"])


@pytest.mark.parametrize(
    "kind,target,keep,states",
    [
        ("ordered", "甲", "乙", ("off",)),
        ("single", "甲", "乙", ("on", "off")),
        ("ordered", "甲", "乙", ("off", "off")),
        ("ordered", "甲", "甲", ("off", "on")),
        ("single", "甲", "乙", ("unknown",)),
        ("uncertain", "甲", "乙", ()),
        ("withdrawn", None, None, ("on",)),
        ("other", "甲", "乙", ("on",)),
        ("single", "甲", "乙", ["on"]),
        ("write", None, None, ()),
    ],
)
def test_no_partial_or_actionable_payload(api, kind, target, keep, states):
    with pytest.raises(ValueError):
        api.Draft(kind, target, keep, states)


def test_fit_reorders_input_and_preserves_actions(api):
    room, examples, x, opts = dataset(api)
    keys = opts["observed"]
    study = api.fit(room, examples, x.flip(0), **(opts | dict(observed=keys[::-1])))
    texts = [t for t, d in examples]
    result = study.predict(room, texts, x, observed=keys, kit=opts["kit"])
    assert [v.joint for v in result] == [d for t, d in examples]
    assert all(v.joint == v.factored == v.agreed for v in result)
    assert result[-1].agreed.states == ("off", "on")
    assert result[-2].agreed.states == ("on", "off")
    for change in [dict(observed=keys[::-1]), dict(kit="0" * 64)]:
        with pytest.raises(ValueError):
            study.predict(room, texts, x, **(dict(observed=keys, kit=opts["kit"]) | change))
    with pytest.raises(ValueError):
        study.predict(room, texts, x[:-1], kit=opts["kit"], observed=keys)
    for change in [dict(training="0" * 64), dict(held=[texts[0]]), dict(observed=keys[:-1] + keys[:1])]:
        with pytest.raises(ValueError):
            api.fit(room, examples, x, **(opts | change))
    with pytest.raises(ValueError, match="missing_sequence_class"):
        api._fit(torch.eye(3), [0, 1, 0], 3)


def test_tie_no_guess_and_disagreement_has_no_joint_approval(api, monkeypatch):
    room, examples, x, opts = dataset(api)
    assert api._decode(("灯1", "灯10"), 1, 0, None) == api.Draft("uncertain")
    tensor = (
        torch.zeros(2, dtype=torch.float64),
        torch.zeros(2, 2, dtype=torch.float64),
        torch.ones(2, dtype=torch.float64),
    )
    assert api._score([tensor] * 9, [torch.eye(2)] * 9) == [None, None]
    study = api.Study(opts["kit"], opts["training"], tuple(range(5)))
    monkeypatch.setattr(api, "_score", lambda block, views: [(2, 1, 0, 0, 1)[block]])
    (res,) = study.predict(room, [examples[0][0]], x[:1], kit=opts["kit"], observed=opts["observed"][:1])
    assert res.joint.states == ("on",) and res.factored.states == ("off", "on")
    assert res.agreed is None


def test_other_class_carries_no_goal_and_direction_sweep_is_isolated(api):
    room, examples, _, opts = dataset(api)
    examples.append(("灯1和灯10现在都关着吗", api.Draft("other")))
    keys = [api.sha(api.encoded(t)) for t, _ in examples]
    opts.update(observed=keys, training=api.training_pin(room, examples, opts["kit"]))
    x = torch.eye(11).reshape(11, 1, 1, 11).expand(11, 3, 3, 11).clone()
    original = api.fit(room, examples, x, **opts)
    alternate = api.fit(room, examples, x, direction_penalty=0.01, **opts)
    assert alternate.direction_penalty == 0.01
    for i, (a, b) in enumerate(zip(original.models, alternate.models, strict=True)):
        assert torch.equal(a[0][1], b[0][1]) == (i < 3)
    for study in (original, alternate):
        results = study.predict(room, [t for t, _ in examples], x, kit=opts["kit"], observed=keys)
        assert [v.agreed for v in results] == [d for t, d in examples]
        assert not results[-1].agreed.states
    for bad in (True, 0.0, float("nan"), 0.1):
        with pytest.raises(ValueError, match="direction_penalty"):
            api.fit(room, examples, x, direction_penalty=bad, **opts)
