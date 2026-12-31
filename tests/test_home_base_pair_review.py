"""Synthetic invariants for the offline two-lamp comparison."""

from copy import deepcopy

import pytest
import torch
from safetensors.torch import save
from test_home_base_contact_kit import contact as contact_fixture
from test_home_base_goal_replay import _scored
from test_home_base_release_audit import trace, trio

contact = contact_fixture


@pytest.fixture
def pair(contact):
    import home_base_pair_review as m

    models = contact[2]["models"]
    label, _, after = trio(m.audit)
    doc = label[0]["record"]
    room = m.audit.coverage._input(doc)
    return m, models, label[0], room, after[0]


@torch.no_grad()
def prefer(net, value):
    head = net.choice[-1]
    head.weight.zero_()
    head.bias.zero_()
    head.bias[value] = 30
    return net


@torch.no_grad()
def state(m, net, expected):
    fx = m.direction.effects
    idx = fx.power.PAIRS.index(expected) if expected else fx.power.OTHER
    last = net.choice[-1]
    last.weight.zero_()
    last.bias.zero_()
    for part, i in zip(last.bias.split((fx.power.COUNT, fx.EACH, fx.EACH)), fx.labels(idx), strict=True):
        part[i] = 30
    return net


def test_identity_and_numeric_integrity(pair):
    m, models, *_ = pair
    base = models["heads"]["scope"]
    raw = save(base.state_dict())
    other = m._restore(base, raw, m.sha(raw))
    assert other is not base and other.lookup == base.lookup and not other.training
    assert not any(p.requires_grad for p in other.parameters())
    with pytest.raises(ValueError, match="invalid_pair_reviewer"):
        m._restore(base, raw + b"x", m.sha(raw))
    weights = deepcopy(base.state_dict())
    weights["embed.weight"].fill_(torch.nan)
    damaged = save(weights)
    with pytest.raises(ValueError, match="invalid_pair_parameters"):
        m._restore(base, damaged, m.sha(damaged))


def test_facts_only_for_whole_turn(pair):
    m, _, label, room, _ = pair
    text = label["record"]["text"]
    plain = [(q["state"], q["question"]) for q in m.audit.final_state_questions(room, text)]
    before = deepcopy(plain)
    enriched = m._context(plain, room, text)
    assert plain == before and enriched[1:3] == plain[1:3]
    for i in (0, 3):
        assert enriched[i][0].pop("本房间已登记的完整设备名") == list(plain[i][0]["点名对象"])
        assert enriched[i][0].pop("地点核对")
    assert enriched == plain
    plain[2][0]["用户原话"] += "！"
    with pytest.raises(ValueError, match="different_pair_question"):
        m._context(plain, room, text)


@pytest.mark.parametrize("mask", [1, 2])
def test_require_both_independent_roles_and_an_effect_before_switching(pair, mask):
    m, models, label, room, _ = pair
    text = label["record"]["text"]
    opts = dict(models=models)
    heads = models["heads"]
    prior = prefer(heads["scope"], 3 - mask)
    expert = prefer(deepcopy(prior), mask)
    _, left, right = models["scope"]
    prefer(left, mask)
    prefer(right, mask)

    def get(codes):
        return _scored(m.named.update.kit.room.replay, label, trace(m.audit, label, codes))

    ops = ("on", "preserve") if mask == 1 else ("preserve", "on")
    receipt = get(["one", *ops, "named_now"])

    def choose():
        return m._choose(opts, expert, room, text, receipt)

    state(m, models["power"], ops)
    changed = choose()
    assert changed["models"]["heads"]["scope"] is expert
    assert heads["scope"] is prior and changed["models"]["heads"]["revision"] is heads["revision"]
    assert m._choose(opts, expert, room, text, get(["pair", "on", "on", "named_now"])) is opts
    for net in (left, right, expert):
        prefer(net, 0)
        assert choose() is opts
        prefer(net, mask)
    state(m, models["power"], tuple("off" if x == "on" else x for x in ops))
    assert choose() is opts
    receipt["h"] = "a" * 64
    with pytest.raises(ValueError, match="mismatched_score_receipt"):
        choose()


@pytest.mark.parametrize("mask", [1, 2])
@pytest.mark.parametrize("op", ["on", "off"])
def test_single_survivor_still_needs_the_right_direction(pair, mask, op):
    m, models, label, room, receipt = pair
    names = m.direction.effects.power._targets(room, label["record"]["text"])
    plan = dict(
        receipt["plan"], steps=[dict(device=names[mask - 1], operation=op)], preserve=[names[2 - mask]]
    )
    before = deepcopy(plan)
    rev = prefer(models["heads"]["revision"], mask)

    def blocked(power, proposal=plan):
        return m._veto(proposal, room, label["record"]["text"], rev, power)

    same = (op, "preserve") if mask == 1 else ("preserve", op)
    power = state(m, models["power"], same)
    assert not blocked(power)
    assert blocked(state(m, power, tuple(reversed(same))))
    assert blocked(state(m, power, tuple(("off" if op == "on" else "on") if x == op else x for x in same)))
    assert blocked(state(m, power, None))
    assert not blocked(None, dict(plan, route="stop", steps=[], preserve=[]))
    prefer(rev, 0)
    assert not blocked(None)
    assert plan == before


@pytest.mark.parametrize("annotation", ["withdrawn", "explicit_preserve"])
def test_conflict_drops_protection_annotations_without_mutating_parent(pair, monkeypatch, annotation):
    m, models, label, room, receipt = pair
    doc = label["record"]
    prefer(models["heads"]["revision"], 1)

    def bundle(net):
        raw = save(net.state_dict())
        return raw, m.sha(raw)

    scope = bundle(models["heads"]["scope"])
    effects = bundle(state(m, models["power"], ("off", "preserve")))
    receipt.update(withdrawn=[], explicit_preserve=[])
    receipt[annotation] = ["灰灯"]
    before = deepcopy(receipt)
    original = m.named.update.kit.Review(receipt, "a" * 64, {}, None)
    batches = []

    def scored(batch):
        batches.append(batch)
        return [], 1

    def substitute(*args):
        def factory(score):
            def advice(record):
                assert record == doc
                score([(q["state"], q["question"]) for q in m.audit.final_state_questions(room, doc["text"])])
                return original

            return advice

        return factory

    monkeypatch.setattr(m.named.update, "_factory", substitute)
    parent = "c" * 64
    key, build = m.experiment(
        parent, None, dict(models=models), None, None, None, None, scope=scope, effects=effects
    )
    result = build(scored)(doc)
    assert parent != key and result.binding != original.binding
    out = m.cli._checked(doc, result)
    assert len(batches) == 1 and out["plan"]["route"] == "stop"
    assert out["plan"]["abstained"] == "unconfirmed_revision_direction"
    assert out["plan"]["executed"] is False
    assert (
        out["plan"]["steps"] == out["plan"]["preserve"] == out["explicit_preserve"] == out["withdrawn"] == []
    )
    assert original.receipt == before

    def mutate(rows):
        rows[0][0].clear()
        return scored(rows)

    with pytest.raises(ValueError, match="mutated_pair_question"):
        build(mutate)(doc)
