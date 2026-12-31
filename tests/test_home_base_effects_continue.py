"""Offline continuation of an existing direction model and strict data separation."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from ldm import home_base as h


@pytest.fixture
def trial(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_effects_continue as study

    fx = study.effects
    room = h.Room("试验间", (h.Device("甲灯", "lamp"), h.Device("乙灯", "lamp")))
    verbs = {"on": "打开", "off": "关闭", "preserve": "别动"}
    rows = [
        (fx.encode(room, verbs[a] + "甲灯，" + verbs[b] + "乙灯"), i)
        for i, (a, b) in enumerate(fx.power.PAIRS)
    ]
    rows.append((fx.encode(room, "甲灯和乙灯开了吗"), fx.power.OTHER))
    new = [(fx.encode(room, "打开甲灯，更正，关掉甲灯，乙灯别动"), fx.power.PAIRS.index(("off", "preserve")))]
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            model = fx.EffectsHead(study.spans.vocabulary([row.sequence for row, _ in rows])).eval()
            yield study, model, rows, new
    finally:
        torch.set_num_threads(previous)


def test_clone_survives_new_vocabulary_and_does_not_touch_parent(trial):
    st, model, old, extra = trial
    options = dict(seed=19, steps=2, size=4, seconds=20)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    inputs = [r for r, _ in (old + extra)]
    clone = st._copy(model, extra)
    assert "更" in clone.lookup and "更" not in model.lookup
    assert clone.eval().predict(inputs) == model.predict(inputs)
    state = torch.random.get_rng_state()
    a = st.continue_fit(model, old, extra, **options)
    b = st.continue_fit(model, old, extra, **options)
    assert not a.training and a.predict(inputs) == b.predict(inputs)
    assert torch.equal(state, torch.random.get_rng_state())
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert any(not torch.equal(v, clone.state_dict()[k]) for k, v in a.state_dict().items())


def test_normalized_duplicates_cannot_cross_partitions(trial):
    st, model, old, extra = trial
    room = h.Room("房间", (h.Device("树灯", "lamp"), h.Device("花灯", "lamp")))
    second = st.effects.encode(room, "打 开树灯！ 打开花灯。")
    assert st.pattern(second) == st.pattern(old[0][0])
    opts = dict(seed=1, steps=1, size=4, seconds=4)
    with pytest.raises(ValueError, match="duplicate_effect_pattern"):
        st.continue_fit(model, old, [(second, 1)], **opts)
    with pytest.raises(ValueError, match="incomplete_effect_replay"):
        st.continue_fit(model, old[:-1], extra, **opts)
    with pytest.raises(ValueError, match="mentions"):
        st.pattern(replace(second, first=second.second))
    with pytest.raises(ValueError, match="mentions"):
        st.pattern(replace(second, second=True))


@pytest.mark.parametrize("edit", [{"seed": False}, {"size": 3}, {"steps": 1201}, {"seconds": 0}])
def test_limits_precede_any_optimizer_step(trial, edit):
    st, model, old, extra = trial
    with pytest.raises(ValueError, match="bounds"):
        st.continue_fit(model, old, extra, **(dict(seed=1, steps=1, size=2, seconds=5) | edit))


def test_anchor_does_not_train_against_a_known_correction(trial):
    st, *_ = trial
    current = torch.zeros(2, 2, requires_grad=True)
    prior = torch.tensor([[8.0, -8.0], [8.0, -8.0]])
    st._anchor(current, prior, torch.tensor([0, 1])).backward()
    assert current.grad[0, 0] < 0
    assert torch.equal(current.grad[1], torch.zeros(2))
