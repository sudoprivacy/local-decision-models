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
