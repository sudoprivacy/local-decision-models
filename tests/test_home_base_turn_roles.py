from dataclasses import replace

import home_base_turn_roles as turns
import pytest
import torch
from home_base_prepare import sha


def data():
    pairs = (("on", "off"), ("preserve", "on"), ("off", "preserve"), ("off", "on"))
    groups, vectors = [], []
    generator = torch.Generator().manual_seed(1262)
    for i, labels in enumerate(pairs):
        rows = []
        names = ("甲", "乙") if i % 2 == 0 else ("乙", "甲")
        for j, task in enumerate(turns.TASKS):
            key = sha(f"case{i}/{j}".encode())
            rows.append(turns.layout.Example(key, names, sha(key.encode())))
            hidden = torch.randn(4, turns.layout.WIDTH, generator=generator) / 250
            hidden[0, j] += 10
            hidden[3, j] += 10
            for slot, role in enumerate(labels, 1):
                hidden[slot, turns.ROLES.index(role)] += 10
            vectors.append((key, hidden))
        groups.append(
            turns.Quartet(
                tuple(rows),
                tuple((r.binding, task) for r, task in zip(rows, turns.TASKS, strict=True)),
                tuple(zip(names, labels, strict=True)),
            )
        )
    reserved = [turns.layout.Example("a" * 64, ("乙", "甲"), "b" * 64)]
    config = dict(parent="c" * 64, catalog="d" * 64)
    return groups, reserved, vectors, config


@pytest.fixture(scope="module")
def fitted():
    groups, held, observations, config = data()
    design = turns.freeze(groups, held, **config)
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        models = turns.train(groups, held, observations, design=design, **config)
        yield models, design, groups, observations
    finally:
        torch.set_num_threads(previous)


def test_outer_task_only_changes_the_actionability(fitted):
    models, design, groups, observations = fitted
    flat = [r for g in groups for r in g.examples]
    scores = turns.predict(models, flat, observations, design=design)
    for i, (ex, result) in enumerate(zip(flat, scores, strict=True)):
        group = groups[i // 4]
        assert result.task == turns.TASKS[i % 4]
        assert result.members == tuple(k for n, k in group.members)
        expected = group.members if i % 4 == 0 else None
        for mode in ("task", "contrasts", "agreement"):
            assert turns.proposed(ex, result, design=design, mode=mode) == expected


def test_member_roles_follow_their_own_hidden_position(fitted):
    models, design, groups, vectors = fitted
    first = groups[0].examples[0]
    second = replace(first, binding="5" * 64, names=first.names[::-1], family="6" * 64)
    _, matrix = vectors[0]
    a, b = turns.predict(
        models, [first, second], [vectors[0], (second.binding, matrix[[0, 2, 1, 3]])], design=design
    )
    assert a.task == b.task == "now"
    assert a.members == b.members[::-1]
    assert dict(turns.proposed(first, a, design=design)) == dict(turns.proposed(second, b, design=design))


@pytest.mark.parametrize(
    "fault",
    ["label", "order", "member", "family", "duplicate", "training", "same", "no_op", "shape", "origin"],
)
def test_split_and_binding_checks(fault):
    groups, held, observations, config = data()
    key = turns.freeze(groups, held, **config)
    first = groups[0]
    if fault == "label":
        groups[0] = replace(first, labels=first.labels[::-1])
    if fault == "order":
        groups[0] = replace(first, examples=first.examples[::-1])
    if fault == "member":
        groups[0] = replace(first, members=first.members[::-1])
    if fault == "family":
        held[0] = replace(held[0], family=first.examples[0].family)
    if fault == "duplicate":
        held[0] = first.examples[0]
    if fault == "training":
        groups[0] = replace(first, members=(("甲", "off"), ("乙", "off")))
    if fault == "same":
        groups[0] = replace(first, members=(("甲", "off"), ("甲", "on")))
    if fault == "no_op":
        groups[0] = replace(first, members=(("甲", "preserve"), ("乙", "preserve")))
    if fault == "shape":
        observations[0] = (observations[0][0], torch.zeros(3, turns.layout.WIDTH))
    if fault == "origin":
        observations[0] = observations[2]
    with pytest.raises(ValueError):
        turns.train(groups, held, observations, design=key, **config)


def test_cannot_read_scores_with_other_head_or_other_request(fitted):
    models, design, groups, vectors = fitted
    row = groups[0].examples[0]
    with pytest.raises(ValueError):
        turns.predict(dict(models, task_now=models["task_later"]), [row], vectors[:1], design=design)
    with pytest.raises(ValueError):
        turns.predict(
            {k: v for k, v in models.items() if k != "versus_later"}, [row], vectors[:1], design=design
        )
    (a,) = turns.predict(models, [row], vectors[:1], design=design)
    for edit in (
        dict(contrasts=(0.0, 1.0, float("nan"))),
        dict(binding="e" * 64),
        dict(names=a.names[::-1]),
        dict(design="d" * 64),
        dict(task="execute"),
        dict(members=("on", "other")),
    ):
        with pytest.raises(ValueError):
            turns.proposed(row, replace(a, **edit), design=design)
    for roles in (("preserve", "preserve"), ("off", None)):
        assert turns.proposed(row, replace(a, members=roles), design=design) is None
    assert turns.proposed(row, replace(a, contrasts=(0.0, 1.0, 1.0)), design=design, mode="agreement") is None
    assert turns._choice([0.5, 0.5, 0.2], turns.ROLES) is None


def test_proposal_must_match_both_roles_and_the_outer_request(fitted):
    models, design, groups, vectors = fitted
    example = groups[1].examples[0]
    (reading,) = turns.predict(models, [example], vectors[4:5], design=design)
    keep, other = example.names
    plan = dict(
        schema="home.turn.experiment.v1",
        mode="advice",
        executed=False,
        inference_ms=5,
        request_binding="a" * 64,
        route="write",
        steps=[dict(device=other, operation="on")],
        preserve=[keep],
    )

    def veto(hypothesis, opinion=reading):
        return turns.would_withhold(hypothesis, example, opinion, design=design)

    assert not veto(plan)
    assert veto(plan, replace(reading, task="later"))
    assert veto(dict(plan, steps=[dict(device=other, operation="off")]))
    assert veto(
        dict(plan, steps=[dict(device=keep, operation="on"), dict(device=other, operation="on")], preserve=[])
    )
    with pytest.raises(ValueError, match="wrong_turn_targets"):
        veto(dict(plan, preserve=["别处"]))
    assert not veto(dict(plan, steps=[], preserve=[], route="stop"), None)
    assert not veto(dict(plan, steps=[dict(device=other, operation="brightness", value=20)]), None)


def test_review_recording_preserves_timing_and_reply_identity(fitted, tmp_path):
    import home_base_mixed_provider as provider

    from ldm.home_base_yeelight import from_snapshot
    from ldm.mentor import room_client

    models, design, _, vectors = fitted
    source = tmp_path / "source.json"
    source.write_bytes(room_client.catalog_bytes())
    catalog = sha(source.read_bytes())
    parent = "e" * 64
    doc = provider.service.catalog(source, catalog)
    room = from_snapshot(doc["room"], doc["snapshot"], registered_scenes=tuple(doc["registered_scenes"]))
    text = "麻烦开筒灯，关闭射灯"
    example = turns.layout.identify(room, text)
    request = provider.service.packet(parent, catalog, text, **provider.FLAGS)
    plan = dict(
        schema="home.turn.experiment.v1",
        mode="advice",
        executed=False,
        inference_ms=4,
        request_binding="c" * 64,
        route="write",
        steps=[dict(device="射灯", operation="off"), dict(device="筒灯", operation="on")],
        preserve=[],
    )

    def recorded(body, count):
        return dict(
            schema=request["schema"],
            plan=body,
            cloud=False,
            scheduled=False,
            planner_ms=6,
            batches=count,
            scope_batches=0,
            binding=provider.service.wire.digest([request, body, 6, count, 0]),
        )

    def review(answer, idx=0, binding=example.binding, raw=text):
        return turns.review_recording(
            models,
            (binding, vectors[idx][1]),
            request,
            answer,
            raw,
            source,
            parent=parent,
            catalog=catalog,
            design=design,
        )

    assert review(recorded(plan, 1))[1] is False
    assert review(recorded(plan, 1), 1)[1] is True
    assert review(recorded(dict(plan, route="mentor", steps=[]), 2), 2)[1] is False
    with pytest.raises(ValueError):
        review(recorded(plan, 2))
    with pytest.raises(ValueError):
        review(recorded(plan, 1), binding="3" * 64)
    with pytest.raises(ValueError):
        review(recorded(plan, 1), raw="请复述一下这句话")
    with pytest.raises(ValueError):
        review(dict(recorded(plan, 1), planner_ms=7))
