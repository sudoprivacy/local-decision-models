"""The partial withdrawal experiment selects one path, never a replacement action."""

from copy import deepcopy
from dataclasses import replace
from itertools import product

import pytest
from safetensors.torch import save
from test_home_base_pair_review import (
    contact as contact_fixture,
)
from test_home_base_pair_review import (
    pair as pair_fixture,
)
from test_home_base_pair_review import (
    prefer,
    state,
)
from test_home_base_purpose_panel import panel as purpose_fixture

contact, pair, panel = contact_fixture, pair_fixture, purpose_fixture


@pytest.fixture
def study(pair):
    import home_base_revision_panel as m

    _, models, label, room, receipt = pair
    return m, models, label["record"], room, receipt


@pytest.mark.parametrize("mask,op", list(product((1, 2), ("on", "off"))))
def test_require_agreement_on_exact_survivor_and_both_effects(study, mask, op):
    m, models, doc, room, receipt = study
    revision = prefer(models["heads"]["revision"], mask)
    scopes = tuple(prefer(net, mask) for net in models["scope"][:2])
    ops = (op, "preserve") if mask == 1 else ("preserve", op)
    code = m.pair.direction.effects.power.PAIRS.index(ops)
    effect = state(m.pair, models["power"], ops)

    def check():
        return m._consensus(doc, revision, scopes, effect)

    assert check() == code
    for net in (*scopes, revision):
        for rejected in (0, 3 - mask, 3):
            prefer(net, rejected)
            assert check() is None
        prefer(net, mask)
    for invalid in (None, tuple(reversed(ops)), ("on", "off"), ("off", "on")):
        state(m.pair, effect, invalid)
        assert check() is None
    assert m._consistent(doc, receipt["plan"], code) == (mask == 1 and op == "on")


@pytest.mark.parametrize(
    "text", ["关青灯", "先开青灯，再关青灯", "青灯开，灰灯亮度调到50%", "灰灯3000K，青灯先关", "打开灯"]
)
def test_unrelated_requests_do_not_consult_revision_models(study, text):
    m, _, doc, _, _ = study
    assert m._consensus(dict(doc, text=text), None, None, None) is None


@pytest.mark.parametrize("selected", [False, True])
@pytest.mark.parametrize("decision", ["stop", "mentor", "correct", "opposite", "other", "both"])
def test_veto_cannot_change_a_step_or_resubmit_a_turn(study, selected, decision):
    m, _, doc, _, receipt = study
    plan = receipt["plan"]
    if decision in ("stop", "mentor"):
        plan.update(route=decision, steps=[], preserve=[])
    elif decision == "opposite":
        plan["steps"][0]["operation"] = "off"
    elif decision == "other":
        plan.update(steps=[dict(device="灰灯", operation="on")], preserve=["青灯"])
    elif decision == "both":
        plan["steps"].append(dict(device="灰灯", operation="off"))
        plan["preserve"] = []
    receipt.update(explicit_preserve=[], withdrawn=plan["preserve"][:])
    original = deepcopy(receipt)
    result = m.pair.named.update.kit.Review(receipt, "a" * 64, {}, None)
    calls = []

    def branch(name):
        def factory(score):
            def review(record):
                assert record == doc
                score(name)
                return result

            return review

        return factory

    code = m.pair.direction.effects.power.PAIRS.index(("on", "preserve"))
    review = m._combine("f" * 64, lambda _: code if selected else None, branch("old"), branch("new"))(
        calls.append
    )
    actual = review(doc)
    assert calls == ["new" if selected else "old"]
    assert original == result.receipt
    got = m.pair.cli._checked(doc, actual)
    if selected and decision in ("other", "opposite", "both"):
        assert got["plan"]["route"] == "stop"
        assert (
            got["plan"]["steps"]
            == got["plan"]["preserve"]
            == got["withdrawn"]
            == got["explicit_preserve"]
            == []
        )
        assert got["plan"]["abstained"] == "revision_consensus_conflict"
    else:
        assert got == original
    assert (actual.binding != result.binding) == selected
    assert got["plan"]["executed"] is False


def test_identity_depends_on_verified_reviewers_and_rejects_duplicates(study, panel):
    m, models, doc, room, receipt = study
    _, save_member = panel
    checks = tuple(save_member(i, 0) for i in range(3))

    def packed(net):
        raw = save(net.state_dict())
        return raw, m.sha(raw)

    scope = packed(models["heads"]["scope"])
    power = packed(models["power"])

    def trial(members, whole=checks):
        return m.experiment(
            "d" * 64,
            None,
            dict(models=models),
            None,
            None,
            None,
            None,
            scope=scope,
            effects=power,
            revision_effects=power,
            reviewers=members,
            checks=whole,
        )[0]

    a, b = (packed(prefer(deepcopy(net), 1)) for net in models["scope"][:2])
    first = trial((a, b))
    assert first != trial((a, b), checks[:2] + (save_member(4, 0),))
    c = packed(prefer(deepcopy(models["scope"][0]), 2))
    assert first != trial((c, b))
    with pytest.raises(ValueError, match="expected_two_scope_updates"):
        trial((a, a))
    with pytest.raises(ValueError, match="repeated_contrast"):
        trial((packed(models["scope"][0]), b))
    with pytest.raises(ValueError, match="invalid_pair_reviewer"):
        trial(((a[0] + b"x", a[1]), b))
    with pytest.raises(ValueError):
        trial((a, b), (replace(checks[0], digest="e" * 64), *checks[1:]))


@pytest.mark.parametrize("survivor", [1, 2])
@pytest.mark.parametrize("other_role", [0, 1, 2, 3, None])
def test_opposition_requires_a_confident_single_survivor_and_two_generations(study, survivor, other_role):
    m, models, doc, room, receipt = study
    plan = deepcopy(receipt["plan"])
    names = m.pair.direction.effects.power._targets(room, doc["text"])
    plan.update(steps=[dict(device=names[survivor - 1], operation="off")], preserve=[names[2 - survivor]])
    old = models["scope"]
    new = deepcopy(old[:2])
    opposed = 3 - survivor
    for model in (*old, *new):
        prefer(model, survivor)
    revision = models["heads"]["revision"]
    if other_role is None:
        import torch

        with torch.no_grad():
            revision.choice[-1].weight.zero_()
            revision.choice[-1].bias.zero_()
    else:
        prefer(revision, other_role)

    def check():
        return m._opposed(doc, plan, revision, old, new)

    assert not check()
    prefer(old[0], opposed)
    assert not check()
    prefer(new[1], opposed)
    assert check() == (other_role == opposed)
    prefer(old[0], survivor)
    assert not check()


@pytest.mark.parametrize(
    "branch", ["stop", "mentor", "double", "single", "brightness", "repeated", "quantity"]
)
def test_target_guard_skips_non_revision_plans(study, branch):
    m, _, doc, _, receipt = study
    plan = deepcopy(receipt["plan"])
    if branch in ("mentor", "stop"):
        plan.update(route=branch, steps=[], preserve=[])
    elif branch == "double":
        plan["steps"].append(dict(device="灰灯", operation="on"))
        plan["preserve"] = []
    elif branch == "single":
        plan["preserve"] = []
    elif branch == "brightness":
        plan["steps"][0].update(operation="brightness", value=80)
    elif branch == "repeated":
        doc = dict(doc, text="开青灯，灰灯不动，重复一遍，打开青灯")
    elif branch == "quantity":
        doc = dict(doc, text="青灯亮度调到80%，灰灯不动")
    assert not m._opposed(doc, plan, None, None, None)


def test_target_guard_rejects_mismatched_preserve(study):
    m, _, doc, _, receipt = study
    plan = dict(receipt["plan"], preserve=["不在原话里的灯"])
    with pytest.raises(ValueError, match="unexpected_revision_targets"):
        m._opposed(doc, plan, None, None, None)


@pytest.mark.parametrize("opposed", [True, False])
def test_fallback_veto_preserves_receipt_and_never_substitutes_or_scores_twice(study, opposed):
    m, _, doc, _, receipt = study
    receipt.update(explicit_preserve=[], withdrawn=receipt["plan"]["preserve"][:])
    before = deepcopy(receipt)
    raw = m.pair.named.update.kit.Review(receipt, "b" * 64, {}, None)
    calls = []

    def factory(score):
        def once(record):
            score("one")
            return raw

        return once

    def unused(_):
        return lambda doc: pytest.fail("must not retry a vetoed turn")

    review = m._combine("d" * 64, lambda _: None, factory, unused, opposed=lambda doc, plan: opposed)(
        calls.append
    )
    after = review(doc)
    result = m.pair.cli._checked(doc, after)
    assert calls == ["one"] and raw.receipt == before
    if not opposed:
        assert after is raw
    else:
        assert after.binding != raw.binding
        assert result["plan"]["route"] == "stop"
        assert result["plan"]["abstained"] == "revision_target_conflict"
        assert (
            result["plan"]["steps"]
            == result["plan"]["preserve"]
            == result["explicit_preserve"]
            == result["withdrawn"]
            == []
        )
        assert result["plan"]["executed"] is False


def test_guarded_and_baseline_sessions_have_different_identities(study, panel):
    m, models, *_ = study
    _, save_member = panel
    checks = tuple(save_member(i, 0) for i in range(3))

    def packed(net):
        data = save(net.state_dict())
        return data, m.sha(data)

    def run(flag):
        arms = tuple(packed(prefer(deepcopy(net), 1)) for net in models["scope"][:2])
        power = packed(models["power"])
        return m.experiment(
            "e" * 64,
            None,
            dict(models=models),
            None,
            None,
            None,
            None,
            scope=packed(models["heads"]["scope"]),
            effects=power,
            revision_effects=power,
            reviewers=arms,
            checks=checks,
            guard_target=flag,
        )[0]

    base = run(False)
    guarded = run(True)
    assert guarded != base and guarded == m.sha(m.encoded([m.TARGET_GUARD, base]))
    with pytest.raises(ValueError, match="invalid_revision_target_guard"):
        run(1)
