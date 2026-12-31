"""A scope experiment cannot mint an operation or change an unrelated reviewer."""

from copy import deepcopy
from itertools import product

import pytest
import torch
from test_home_base_contact_kit import contact as contact_fixture
from test_home_base_goal_replay import _scored
from test_home_base_release_audit import trace, trio

contact = contact_fixture


@pytest.fixture
def select_scope(contact):
    import home_base_scope_specialist

    return home_base_scope_specialist


def _vote(index):
    return tuple(float(i == index) for i in range(4))


@pytest.mark.parametrize("mask", [1, 2])
def test_requires_cancel_then_agreement(select_scope, mask):
    m = select_scope
    original = (_vote(0), (0.4, 0.3, 0.2, 0.1), _vote(mask))
    for i, j in product(range(4), repeat=2):
        refined = (_vote(i), _vote(j))
        assert (m.select(mask, original, refined) is m.Arm.SPECIALIST) == (i == j == mask)
        assert m.select(mask, (_vote(mask),) * 3, refined) is m.Arm.ORIGINAL
    marginal = tuple(0.9 if i == mask else 0.1 if i == 0 else 0 for i in range(4))
    assert m.select(mask, original, (_vote(mask), marginal)) is m.Arm.ORIGINAL
    with pytest.raises(ValueError, match="invalid_role_scores"):
        m.select(mask, original, (_vote(mask), (float("nan"), 0, 0, 0)))


def test_invalid_inputs(select_scope):
    original = (_vote(0),) * 3
    for mask in (True, 0, 3, "1"):
        with pytest.raises(ValueError, match="one_lamp"):
            select_scope.select(mask, original, (_vote(1),) * 2)
    with pytest.raises(ValueError, match="two_revised"):
        select_scope.select(1, original, (_vote(1),))


def _versions(contact, mask):
    kit, training, inputs = contact

    def bundle(items):
        raw = kit.pack(training, **items)
        return raw, kit.sha(raw)

    before = deepcopy(inputs)
    with torch.no_grad():
        for model in before["models"]["scope"]:
            model.choice[-1].bias[0] += 50
        after = deepcopy(before)
        for model in after["models"]["scope"][1:]:
            model.choice[-1].bias[mask] += 100
    return bundle(before), bundle(after), training


@pytest.mark.parametrize("mask", [1, 2])
def test_review_is_bound_to_both_mentions_and_original_score(select_scope, contact, mask):
    m = select_scope
    audit = m.trial.audit
    choose = m.build(*_versions(contact, mask), scope_only=True)
    label = trio(audit)[0][0]
    record = label["record"]

    def scored(*codes):
        return _scored(m.trial.replay, label, trace(audit, label, codes))

    for i, op in product((1, 2), ("on", "off")):
        values = ["one", "preserve", "preserve", "named_now"]
        values[i] = op
        receipt = scored(*values)
        assert (choose(record, receipt) is m.Arm.SPECIALIST) == (mask == i)
    assert choose(record, scored("pair", "on", "off", "named_now")) is m.Arm.ORIGINAL
    for text in (
        "打开青灯",
        "青灯开，青灯再关",
        "青灯打开，灰灯调到30%",
        "青灯开，灰灯三成",
        "灰灯不动，青灯调至3500K",
    ):
        assert choose(dict(record, text=text), None) is m.Arm.ORIGINAL
    receipt["h"] = "a" * 64
    with pytest.raises(ValueError, match="mismatched_score_receipt"):
        choose(record, receipt)


@pytest.mark.parametrize("op", ["off", "on"])
def test_surviving_lamp_alone_does_not_confirm_direction(select_scope, contact, op):
    m = select_scope
    kit, training, inputs = contact
    effects = m.direction.effects
    code = effects.power.PAIRS.index(("on", "preserve"))
    with torch.no_grad():
        head = inputs["models"]["power"].choice[-1]
        head.weight.zero_()
        head.bias.zero_()
        for chunk, i in zip(
            head.bias.split((effects.power.COUNT, effects.EACH, effects.EACH)),
            effects.labels(code),
            strict=True,
        ):
            chunk[i] = 20
    a, b, _ = _versions(contact, 1)
    audit = m.trial.audit
    label = trio(audit)[0][0]
    receipt = _scored(m.trial.replay, label, trace(audit, label, ["one", op, "preserve", "named_now"]))
    record = label["record"]
    assert m.build(a, b, training, scope_only=True)(record, receipt) is m.Arm.SPECIALIST
    arm = m.build(a, b, training)(record, receipt)
    assert (arm is m.Arm.SPECIALIST) == (op == "on")
    replacement = kit.restore(*a, training)
    code = effects.power.PAIRS.index(("off", "preserve"))
    with torch.no_grad():
        bias = replacement["models"]["power"].choice[-1].bias
        bias.zero_()
        for chunk, i in zip(
            bias.split((effects.power.COUNT, effects.EACH, effects.EACH)), effects.labels(code), strict=True
        ):
            chunk[i] = 20
    raw = kit.pack(training, **replacement)
    third = raw, kit.sha(raw)
    arm = m.build(a, b, training, contrast_power=third)(record, receipt)
    assert (arm is m.Arm.SPECIALIST) == (op == "off")
    with pytest.raises(ValueError, match="only_direction_change"):
        m.build(a, b, training, contrast_power=b)
    with pytest.raises(ValueError, match="invalid_scope_experiment"):
        m.build(a, b, training, scope_only=True, contrast_power=third)
    with pytest.raises(ValueError, match="invalid_scope_experiment"):
        m.build(a, b, training, scope_only=1)


def test_bundle_identity_and_independence(select_scope, contact):
    kit, training, _ = contact
    a, b, _ = _versions(contact, 1)
    with pytest.raises(ValueError):
        select_scope.build(a, (b[0], "a" * 64), training)
    for key in ("duplicate", "single", "unrelated"):
        changed = kit.restore(*b, training)
        if key == "duplicate":
            head = kit.restore(*a, training)["models"]["scope"][1]
            changed["models"]["scope"] = (*changed["models"]["scope"][:2], deepcopy(head))
        elif key == "single":
            changed["models"]["scope"] = (
                *changed["models"]["scope"][:2],
                kit.restore(*a, training)["models"]["scope"][2],
            )
        else:
            with torch.no_grad():
                changed["models"]["power"].embed.weight[1, 0] += 0.125
        raw = kit.pack(training, **changed)
        with pytest.raises(ValueError, match="repeated_contrast_model|two_lamp_scope_changes"):
            select_scope.build(a, (raw, kit.sha(raw)), training)
