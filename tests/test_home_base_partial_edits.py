"""Offline regression for one protected lamp versus retracting the entire turn."""

from dataclasses import replace

import home_base_partial_edits as edits
import pytest
import torch
from home_base_prepare import sha


def groups():
    def sample(key):
        return edits.turns.layout.Example(sha(key.encode()), ("甲", "乙"), sha(("family/" + key).encode()))

    examples = []
    for i, slot in enumerate((0, 1, 1, 0)):
        turns = tuple(sample(f"{i}/{key}") for key in edits.TASKS)
        names = turns[0].names
        labels = tuple((e.binding, k) for e, k in zip(turns, edits.TASKS, strict=True))
        values = ("on", "off") if i % 2 else ("off", "on")
        members = tuple(zip(names, values, strict=True))
        full = edits.turns.Quartet(turns, labels, members)
        hold, drop = sample(f"{i}/hold"), sample(f"{i}/drop")
        answers = ((hold.binding, *members[slot], "preserve"), (drop.binding, *members[slot], "withdraw"))
        examples.append(edits.Edits(full, hold, drop, answers))
    return examples, [sample("unseen")], dict(parent="a" * 64, catalog="b" * 64)


def test_two_readouts_share_bound_vectors_and_scope_survives_restore(tmp_path):
    import home_base_readout_pack as pack

    group, held, cfg = groups()
    design = edits.freeze([], group, held, **cfg)
    records = list(edits._expanded([], group))
    vectors = []
    for r, task, roles in records:
        x = torch.zeros((4, edits.turns.layout.WIDTH))
        x[0, edits.TASKS.index(task)] = 1
        for k, v in enumerate(roles, 1):
            x[k, edits.ROLES.index(v)] = 1
            if v in edits.SCOPES:
                x[3, edits.SCOPES.index(v)] = 1
                x[3, 5 + k] = 1
        if not set(roles).intersection(edits.SCOPES):
            x[3, 0] = 1
        vectors.append((r.binding, x))
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        models = edits.train([], group, held, vectors, **cfg, design=design)
        samples = [x for x, _, _ in records]
        predicted = edits.predict(models, samples, vectors, design=design)
        pins = {}
        for k, model in models.items():
            path = tmp_path / (k + ".private.safetensors")
            blob = pack.serialize(model)
            path.write_bytes(blob)
            pins[k] = sha(blob)
        restored = edits.restore(tmp_path, pins, design=design)
        assert predicted == edits.predict(restored, samples, vectors, design=design)
        with pytest.raises(ValueError, match="checkpoints"):
            edits.restore(tmp_path, {}, design=design)
        with pytest.raises(ValueError, match="contract"):
            edits.restore(tmp_path, pins, design="d" * 64)
        with pytest.raises(ValueError, match="digest"):
            edits.restore(tmp_path, dict(pins, task_now=pins["task_cancel"]), design=design)
        for (r, task, roles), p in zip(records, predicted, strict=True):
            assert p.task == task
            for mode in ("flat", "structured"):
                result = edits.roles(r, p, design=design, mode=mode)
                assert result == (tuple(zip(r.names, roles, strict=True)) if task == "now" else ())
        with pytest.raises(ValueError, match="capture"):
            edits.predict(models, samples, vectors[::-1], design=design)
        with pytest.raises(ValueError, match="contract"):
            edits.predict(models, samples, vectors, design="d" * 64)
        with pytest.raises(ValueError, match="changed_edit"):
            edits.train([], group[::-1], held, vectors, **cfg, design=design)
    finally:
        torch.set_num_threads(old)


@pytest.mark.parametrize("key", ["reshuffle", "unknown", "changed", "renamed", "wrong_action", "duplicate"])
def test_rejects_ambiguous_supervision(key):
    group, held, cfg = groups()
    e = group[0]
    first, second = e.labels
    if key == "reshuffle":
        e = replace(e, labels=e.labels[::-1])
    elif key == "unknown":
        e = replace(e, labels=((first[0], "丙", *first[2:]), second))
    elif key == "changed":
        e = replace(e, labels=(first, (second[0], *e.full.members[1], "withdraw")))
    elif key == "renamed":
        e = replace(e, drop=replace(e.drop, names=e.drop.names[::-1]))
    elif key == "wrong_action":
        e = replace(e, labels=((first[0], first[1], "on", first[3]), second))
    else:
        e = replace(e, hold=e.drop, labels=((e.drop.binding, *first[1:]), second))
    with pytest.raises(ValueError):
        edits.freeze([], [e, *group[1:]], held, **cfg)


def test_masked_and_direct_leaks_both_fail():
    group, held, cfg = groups()
    for conflict in (group[0].hold, replace(held[0], family=group[0].drop.family)):
        with pytest.raises(ValueError, match="overlapping_edit"):
            edits.freeze([], group, [conflict], **cfg)
    with pytest.raises(ValueError, match="conflicting_edit"):
        edits.freeze(
            [], [replace(group[0], drop=replace(group[0].drop, family=group[0].hold.family))], held, **cfg
        )


@pytest.fixture
def record():
    r = groups()[0][0].drop
    return r, edits.Reading(
        r.binding, "e" * 64, r.names, "now", ("on", "off"), "withdraw", True, ("on", "off")
    )


@pytest.mark.parametrize("scope", ["preserve", "withdraw"])
@pytest.mark.parametrize("slot", [True, False])
def test_protect_correct_member_only(scope, slot, record):
    r, p = record
    changed = replace(p, scope=scope, first_active=slot)
    result = edits.roles(r, changed, mode="structured", design=p.design)
    assert dict(result) == ({"甲": "on", "乙": scope} if slot else {"甲": scope, "乙": "off"})
    assert dict(edits.roles(r, changed, design=p.design, mode="flat")) == {"甲": "on", "乙": "off"}


@pytest.mark.parametrize("task", ["cancel", "report", "later", None])
def test_outer_task_cannot_be_overridden_by_members(task, record):
    r, p = record
    for mode in ("structured", "flat"):
        assert not edits.roles(r, replace(p, task=task), design=p.design, mode=mode)


@pytest.mark.parametrize("patch", [dict(scope=None), dict(first_active=None), dict(powers=(None, "off"))])
def test_no_guess_or_partial_completion(patch, record):
    r, p = record
    assert not edits.roles(r, replace(p, **patch), design=p.design, mode="structured")
    assert not edits.roles(r, replace(p, flat=("preserve", "withdraw")), design=p.design, mode="flat")


@pytest.mark.parametrize(
    "patch",
    [dict(binding="x"), dict(first_active=1), dict(scope="write"), dict(powers=("on",)), dict(task="")],
)
def test_bad_readings(patch, record):
    r, p = record
    with pytest.raises(ValueError, match="invalid_edit"):
        edits.roles(r, replace(p, **patch), design=p.design, mode="structured")


@pytest.mark.parametrize(
    ("change", "keep", "stop"),
    [
        ({"甲": "on"}, ["乙"], False),
        ({"甲": "on"}, [], True),
        ({"甲": "on", "乙": "off"}, [], True),
        ({"甲": "off"}, ["乙"], True),
        ({"乙": "on"}, ["甲"], True),
    ],
)
def test_compare_effects_without_editing_or_completing_a_plan(record, change, keep, stop):
    from copy import deepcopy

    r, p = record
    plan = dict(
        schema="home.turn.experiment.v1",
        mode="advice",
        executed=False,
        inference_ms=3,
        request_binding="a" * 64,
        steps=[dict(device=n, operation=op) for n, op in change.items()],
        preserve=keep,
        route="write",
    )
    copy = deepcopy(plan)
    assert edits.would_withhold(plan, r, p, design=p.design) is stop
    assert edits.would_withhold(plan, r, replace(p, task="cancel"), design=p.design)
    assert plan == copy
    with pytest.raises(ValueError, match="unexpected_edit_device"):
        edits.would_withhold(dict(plan, preserve=["丙"]), r, p, design=p.design)
    with pytest.raises(ValueError):
        edits.would_withhold(dict(plan, executed=True), r, p, design=p.design)
    assert not edits.would_withhold(dict(plan, route="stop", steps=[], preserve=[]), r, p, design=p.design)


@pytest.mark.parametrize("margin", [-1.0, 0.0, 0.2])
def test_intent_can_only_remove_a_plan(margin, record):
    import home_base_delegation_readout as intent

    r, p = record
    plan = dict(
        schema="home.turn.experiment.v1",
        mode="advice",
        executed=False,
        inference_ms=3,
        request_binding="a" * 64,
        steps=[dict(device="甲", operation="on")],
        preserve=["乙"],
        route="write",
    )
    expected = "d" * 64
    vote = intent.Opinion(r.binding, expected, margin)

    def review(sample, observation):
        return edits.review_intent(plan, r, sample, design=p.design, opinion=observation, expected=expected)

    assert review(p, vote) is (margin <= 0)
    assert review(replace(p, task="cancel"), vote)
    assert review(replace(p, first_active=False), vote)
    for bad in (
        replace(vote, contract="b" * 64),
        replace(vote, binding="c" * 64),
        replace(vote, margin=float("nan")),
        replace(vote, margin=True),
    ):
        with pytest.raises(ValueError, match="unbound_edit_intent"):
            review(p, bad)
