"""Invariants for the offline one-lamp scope comparison."""

from copy import deepcopy

import pytest
import torch
from safetensors.torch import save
from test_home_base_goal_replay import _scored
from test_home_base_pair_review import contact as contact_fixture
from test_home_base_pair_review import pair as pair_fixture
from test_home_base_pair_review import prefer, state, trace

contact = contact_fixture
pair = pair_fixture


def _pack(net, api):
    raw = save(net.state_dict())
    return raw, api.sha(raw)


@pytest.fixture
def case(pair):
    import home_base_preserve_scope as preserve

    api, models, label, _, _ = pair
    options = dict(models=models, unchanged=object())

    def vote(*terms):
        return _scored(api.named.update.kit.room.replay, label, trace(api.audit, label, list(terms)))

    def bind(mask, proposed, *, parent="a" * 64, damage=None):
        scope = prefer(deepcopy(models["heads"]["scope"]), mask)
        effect = state(api, deepcopy(models["power"]), proposed)
        checks = dict(scope=_pack(scope, api), effects=_pack(effect, api))
        if damage:
            raw, digest = checks[damage]
            checks[damage] = raw + b"x", digest

        def before(doc, receipt):
            return options, (True, False)

        return preserve.bind(parent, before, options, **checks)

    return api, options, label["record"], vote, bind


@pytest.mark.parametrize("mask", [1, 2])
@pytest.mark.parametrize("power", ["on", "off"])
def test_binds_only_the_scope_model(case, mask, power):
    api, opts, doc, vote, bind = case
    models = opts["models"]
    ops = (power, "preserve") if mask == 1 else ("preserve", power)
    prefer(models["heads"]["scope"], 3 - mask)
    state(api, models["power"], ops)
    pin, choose = bind(mask, ops)
    assert pin == bind(mask, ops)[0] and pin != bind(mask, ops, parent="b" * 64)[0]
    receipt = vote("one", *ops, "named_now")
    before = deepcopy((doc, receipt))
    result, flags = choose(doc, receipt)
    assert flags == (True, False, True) and before == (doc, receipt)
    assert result["unchanged"] is opts["unchanged"]
    updated = result["models"]
    assert all(updated[k] is v for k, v in models.items() if k != "heads")
    for name, head in models["heads"].items():
        assert (head is updated["heads"][name]) == (name != "scope")
    assert not updated["heads"]["scope"].training
    assert all(not p.requires_grad for p in updated["heads"]["scope"].parameters())
    assert choose(doc, vote("pair", "on", "off", "named_now"))[0] is opts
    assert choose(doc, vote("one", *ops, "named_now"))[1][-1]


@pytest.mark.parametrize("prior", [("off", "preserve"), ("preserve", "on"), ("on", "on"), None])
def test_explicit_counterproposal_remains_a_veto(case, prior):
    api, opts, doc, vote, bind = case
    models = opts["models"]
    prefer(models["heads"]["scope"], 2)
    state(api, models["power"], prior)
    ops = ("on", "preserve")
    _, choose = bind(1, ops)
    assert choose(doc, vote("one", *ops, "named_now")) == (opts, (True, False, False))


@pytest.mark.parametrize("other", [("off", "preserve"), ("preserve", "on"), ("on", "on"), None])
def test_new_verifier_must_support_every_effect(case, other):
    api, opts, doc, vote, bind = case
    models = opts["models"]
    prefer(models["heads"]["scope"], 2)
    ops = ("on", "preserve")
    state(api, models["power"], ops)
    _, choose = bind(1, other)
    assert choose(doc, vote("one", *ops, "named_now"))[0] is opts


def test_unconfirmed_prior_needs_new_verification_and_bound_input(case):
    _, opts, doc, vote, bind = case
    models = opts["models"]
    prefer(models["heads"]["scope"], 2)
    with torch.no_grad():
        last = models["power"].choice[-1]
        last.weight.zero_()
        last.bias.zero_()
    ops = ("on", "preserve")
    receipt = vote("one", *ops, "named_now")
    _, choose = bind(1, ops)
    assert choose(doc, receipt)[1][-1]
    assert bind(0, ops)[1](doc, receipt)[0] is opts
    assert bind(1, ("off", "preserve"))[1](doc, receipt)[0] is opts
    changed = dict(doc, text=doc["text"] + "！")
    with pytest.raises(ValueError):
        choose(changed, receipt)
    assert choose(dict(doc, text=doc["text"] + "调到35%"), receipt)[0] is opts
    prefer(models["heads"]["scope"], 3)
    assert choose(doc, receipt)[0] is opts


@pytest.mark.parametrize("damaged", ["scope", "effects"])
def test_corrupt_checkpoint(case, damaged):
    *_, bind = case
    with pytest.raises(ValueError, match="invalid_pair_reviewer"):
        bind(1, ("on", "preserve"), damage=damaged)
