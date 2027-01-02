from dataclasses import replace

import home_base_lamp_update as update
import home_base_registered_release as release
import pytest
import torch
from test_home_base_shadow import KEYS, ROOM, prepare

plans = update.plans


@pytest.fixture
def sample(tmp_path):
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        _, _, candidate = prepare(tmp_path)
        training = (
            ("帮我关掉边灯", "write", ("off",), "direct"),
            ("打开顶灯", "write", ("on",), "direct"),
            ("刚才说的开边灯取消", "stop", ("on",), "cancel"),
            ("他提到关顶灯", "stop", ("off",), "report"),
            ("一小时后开边灯", "mentor", ("on",), "later"),
            ("顶灯调到55%，边灯关掉", "write", ("brightness:55", "off"), "direct"),
        )
        examples = tuple(plans.Example(update.frame(ROOM, t), g, r) for t, g, r, _ in training)
        tasks = tuple(r[3] for r in training)
        other = replace(ROOM, name="新厅")
        held = (update.frame(other, "帮忙把顶灯熄了呀"),)
        gen = torch.Generator().manual_seed(69)
        vectors = tuple((e.frame.binding, torch.randn(len(e.roles) + 2, 3, generator=gen)) for e in examples)
        contract = update.freeze(examples, tasks, held, parent=candidate.digest)
        yield candidate, examples, tasks, held, vectors, contract
    finally:
        torch.set_num_threads(old)


def test_capture_prompt_must_match_registered_scoring():
    lamp = update.lamp
    t = "关掉边灯"
    f = update.frame(ROOM, t)
    assert f.binding == update.sha(update.encoded(lamp.questions(ROOM, t, arm="context")))
    assert lamp.frames.identify(ROOM, t).binding != f.binding
    both = "打开顶灯，边灯调至75%"
    assert update.frame(ROOM, both) == lamp.frames.identify(ROOM, both)
    with pytest.raises(ValueError):
        update.frame(ROOM, "把帘子拉开")


def test_export_reloads_deterministically_and_parent_unchanged(tmp_path, sample):
    parent, examples, tasks, held, vec, contract = sample
    before = [h.weight.clone() for b in parent.banks for h in b.values()]
    first = update.fit(parent, examples, tasks, held, vec, contract=contract)
    second = update.fit(parent, examples, tasks, held, vec, contract=contract)
    path = tmp_path / "trial"
    digest = update.export(path, *first)
    assert digest != parent.digest
    restored = update.shadow.load(path, digest=digest, base_digest=KEYS.base)
    assert restored.keys == second[0] and restored.keys.lamps == parent.keys.lamps
    assert restored.keys.plan != parent.keys.plan
    assert any(not torch.equal(h.weight, restored.banks[1][n].weight) for n, h in parent.banks[1].items())
    for i, n, _, _ in update.shadow._schema(restored.keys):
        a, b, h = restored.banks[i][n], second[1][i][n], parent.banks[i][n]
        assert (
            torch.equal(a.weight, b.weight) and torch.equal(a.center, h.center) and a.intercept == h.intercept
        )
    assert all(
        torch.equal(a, b)
        for a, b in zip(before, (h.weight for bank in parent.banks for h in bank.values()), strict=True)
    )
    with pytest.raises(ValueError):
        update.export(tmp_path / "wrong", parent.keys, first[1])


@pytest.mark.parametrize(
    "fault",
    ["family", "catalog", "wrong_task", "missing", "misordered", "foreign", "nan", "threads", "new_label"],
)
def test_split_and_tensor_binding(sample, fault):
    parent, examples, tasks, held, vec, contract = sample
    if fault == "family":
        held = (update.frame(replace(ROOM, name="新厅"), "帮我关掉顶灯"),)
    if fault == "catalog":
        held = (update.frame(ROOM, "把顶灯关上呀"),)
    if fault == "wrong_task":
        tasks = ("report", *tasks[1:])
    if fault == "missing":
        tasks = tasks[:-1]
    if fault == "misordered":
        vec = vec[::-1]
    if fault == "foreign":
        parent = replace(parent, digest="e" * 64)
    if fault == "nan":
        vec[0][1][0, 0] = torch.nan
    if fault == "threads":
        torch.set_num_threads(2)
    if fault == "new_label":
        examples = (replace(examples[0], roles=("on",)), *examples[1:])
    with pytest.raises(ValueError):
        update.fit(parent, examples, tasks, held, vec, contract=contract)


def test_margin_is_frozen_before_accessing_vectors(sample):
    parent, examples, tasks, held, vectors, contract = sample
    other = update.freeze(examples, tasks, held, parent=parent.digest, margin=1.0)
    assert other != contract
    with pytest.raises(ValueError, match="unbound_lamp_training"):
        update.fit(parent, examples, tasks, held, vectors, contract=contract, margin=1.0)
    with pytest.raises(ValueError, match="invalid_lamp_margin"):
        update.freeze(examples, tasks, held, parent=parent.digest, margin=True)
    keys, _ = update.fit(parent, examples, tasks, held, vectors, contract=other, margin=1.0)
    assert keys.scope != parent.keys.scope


def test_margin_update_moves_both_classes_and_is_bounded():
    zero = torch.zeros(2, dtype=torch.float64)
    bank = {name: update.ridge.Readout(zero, zero.clone(), 0.0, KEYS.plan) for name in ("off", "on")}
    x = torch.eye(2, dtype=torch.float64)
    result = update._correct(bank, x, ["off", "on"], float("inf"))
    assert plans._winners(result, x, KEYS.plan) == ["off", "on"]
    with pytest.raises(TimeoutError):
        update._correct(bank, x, ["off", "on"], 0)


def test_optional_update_bound_to_same_unmodified_parent(tmp_path, sample):
    parent, examples, tasks, held, vec, contract = sample
    path = tmp_path / "lamps"
    keys, banks = update.fit(parent, examples, tasks, held, vec, contract=contract)
    digest = update.export(path, keys, banks)
    child = release._lamp_candidate(parent, path, digest)
    assert child.digest == digest and child.keys == keys
    assert release._lamp_candidate(parent, None, None) is None
    for directory, pin in ((path, None), (None, digest)):
        with pytest.raises(ValueError, match="incomplete_lamp_update"):
            release._lamp_candidate(parent, directory, pin)
    with pytest.raises(ValueError, match="wrong_shadow_digest"):
        release._lamp_candidate(parent, path, parent.digest)
    with pytest.raises(ValueError, match="wrong_lamp_update_keys"):
        release._lamp_candidate(child, path, digest)
    for i, field in ((0, "weight"), (5, "weight"), (1, "center"), (2, "intercept")):
        role = next(iter(banks[i]))
        head = banks[i][role]
        different = replace(head, **{field: getattr(head, field) + 1})
        altered = tuple({**b, role: different} if j == i else b for j, b in enumerate(banks))
        folder = tmp_path / f"changed-{i}"
        pin = update.export(folder, keys, altered)
        with pytest.raises(ValueError, match="wrong_lamp_update_parent"):
            release._lamp_candidate(parent, folder, pin)
