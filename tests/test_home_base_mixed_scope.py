"""Isolation and model binding for the mixed lamp and contact scope review."""

from pathlib import Path

import pytest
import torch
from safetensors.torch import save


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_mixed_scope as scope
    import home_base_mixed_scope_fit as fit

    doc = dict(
        room="厅",
        registered_rooms=["厅", "隔间"],
        snapshot=dict(
            devices=[
                dict(label="大灯", product_type=3, state={}),
                dict(label="小灯", product_type=3, state={}),
                dict(label="双联", product_type=13, state=dict(channel_power={"1": False, "2": True})),
                dict(label="卷柜", product_type=7, state=dict(channel_power={"1": False, "2": True})),
            ]
        ),
    )
    return scope, fit, doc


@pytest.mark.parametrize(
    "text,joint",
    [
        ("开大灯，同时开双联背光", True),
        ("把小灯打开，卷柜第一路合上", True),
        ("卷柜和小灯都别改", True),
        ("帮我翻译大灯和双联", True),
        ("明天打开小灯和双联背光", True),
        ("开大灯", False),
        ("开小灯和大灯", False),
        ("开卷柜和双联背光", False),
        ("开大灯、双联背光和小灯", False),
        ("开双联背光还有大灯。大灯不要开", False),
    ],
)
def test_only_catalog_selects_the_reviewer_once(lab, text, joint):
    scope, _, doc = lab
    called = []

    def variant(tag):
        def factory(score):
            def review(record):
                called.append((tag, record["text"]))
                return score(record["text"])

            return review

        return factory

    review = scope.select(variant(False), variant(True))(lambda text: "stop")
    assert review(dict(doc, text=text)) == "stop"
    assert called == [(joint, text)]


def _parts(fit):
    chars = tuple(sorted("零一二三四五六七八九甲乙"))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(83)
        return [fit.roles.RoleHead(chars).eval() for _ in range(5)]


def test_new_panel_keeps_one_original_and_the_same_count_gate(lab):
    scope, fit, _ = lab
    a, b, c, u, v = _parts(fit)

    def part(model):
        raw = save(model.state_dict())
        return raw, scope.sha(raw)

    opts = dict(models=dict(check_count=True, scope=(a, b, c), referee=object()))
    weights = part(u), part(v)
    mixed = scope.options(opts, weights)
    assert opts["models"]["scope"] == (a, b, c)
    left, general, right = mixed["models"]["scope"]
    assert general is b and mixed["models"]["check_count"] is True
    assert mixed["models"]["referee"] is opts["models"]["referee"]
    for parent, loaded in [(u, left), (v, right)]:
        assert not loaded.training
        assert all(torch.equal(p, q) for p, q in zip(parent.parameters(), loaded.parameters(), strict=True))
    with pytest.raises(ValueError, match="count_check_required"):
        scope.options(dict(models=dict(opts["models"], check_count=False)), weights)
    with pytest.raises(ValueError, match="expected_two_mixed"):
        scope.options(opts, (weights[0], weights[0]))
    with pytest.raises(ValueError, match="repeated_contrast"):
        scope.options(opts, (part(b), weights[1]))
    with pytest.raises(ValueError, match="invalid_pair"):
        scope.options(opts, ((weights[0][0], "a" * 64), weights[1]))


def test_deduplicate_phrasing_before_training(lab):
    scope, fit, doc = lab
    import home_base_role_numbers as numbers

    room = scope.reviewed.named.update.kit.amounts._input(dict(doc, text="大灯"))

    def encode(t):
        return numbers.encode(room, t)

    held = encode("卷柜第2路闭合，大灯不动")
    same = encode("双联第1路闭合 小灯不动。")
    assert fit.fingerprint(same) == fit.fingerprint(held)
    args = dict(seed=5, steps=1, size=4, seconds=10)
    orig = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        model = _parts(fit)[0]
        samples = [
            (encode(t), i)
            for i, t in enumerate(
                ["小灯和双联不要动", "打开大灯，卷柜照旧", "卷柜别动，打开大灯", "打开小灯和双联背光"]
            )
        ]
        for extra in [[(same, 1)], [samples[0]]]:
            with pytest.raises(ValueError, match="repeated_scope"):
                fit.fit(model, samples + extra, [held], **args)
        with pytest.raises(ValueError, match="incomplete_scope"):
            fit.fit(model, samples[:-1], [held], **args)
        updated, pin = fit.fit(model, samples, [held], **args)
        assert not updated.training and not model.training and len(pin) == 64
        assert all(not p.requires_grad for p in updated.parameters())
        assert updated.lookup == model.lookup
    finally:
        torch.set_num_threads(orig)
