from dataclasses import replace
from pathlib import Path

import pytest
import torch


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_delegation_readout as study

    count = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield study
    finally:
        torch.set_num_threads(count)


@pytest.fixture
def data(study):
    row = study.dual.layout.Example
    entries = [row(f"{n:064x}", ("甲灯", "乙灯"), f"{n + 12:064x}") for n in range(6)]
    vectors = []
    for n, entry in enumerate(entries):
        x = torch.zeros(4, 4096)
        x[0, 0] = x[3, 0] = 1 if n % 2 == 0 else -1
        x[1:3] = n * 1000
        vectors.append((entry.binding, x))
    return [(entries[0], entries[1]), (entries[2], entries[3])], entries[4:], vectors


@pytest.fixture
def plan():
    return dict(
        schema="home.turn.experiment.v1",
        mode="advice",
        route="write",
        executed=False,
        request_binding="c" * 64,
        inference_ms=12,
        steps=[dict(device="乙灯", operation="off"), dict(device="甲灯", operation="on")],
        preserve=[],
    )


@pytest.mark.parametrize("arm", ["intent", "review", "joint"])
def test_bound_holdout_and_checkpoint(study, data, plan, tmp_path, arm):
    pairs, reserved, captures = data
    params = dict(parent="b" * 64, catalog="a" * 64, split=study.freeze(pairs, reserved), arm=arm)
    contract = study.contract(**params)
    fitted = study.train(pairs, reserved, captures[:4], **params)
    path = tmp_path / "purpose.private.safetensors"
    path.write_bytes(study.dual.pack.serialize(fitted))
    digest = study.sha(path.read_bytes())
    model = study.dual.pack.restore(path, digest, contract)
    judgments = study.opinions(model, reserved, captures[4:], **params)
    assert judgments == study.opinions(fitted, reserved, captures[4:], **params)
    for i, (entry, judgment) in enumerate(zip(reserved, judgments, strict=True)):
        assert study.would_withhold(plan, entry, judgment, contract) is bool(i)
    with pytest.raises(ValueError, match="wrong_feature_contract"):
        study.opinions(model, reserved, captures[4:], **dict(params, catalog="c" * 64))
    with pytest.raises(ValueError, match="wrong_readout_digest"):
        study.dual.pack.restore(path, "0" * 64, contract)
    with pytest.raises(ValueError, match="wrong_exclusion_count"):
        study.train(pairs, reserved, captures, **params)
    with pytest.raises(ValueError, match="changed_delegation_split"):
        study.train(pairs[::-1], reserved, captures[:4], **params)
    with pytest.raises(ValueError, match="wrong_exclusion_capture"):
        study.opinions(model, reserved, captures[4:][::-1], **params)


def test_split_rejects_leaks_and_label_conflicts(study, data):
    pairs, held, _ = data
    a, b = pairs[0]
    with pytest.raises(ValueError, match="overlapping"):
        study.freeze(pairs, [replace(held[0], family=b.family, names=b.names[::-1])])
    with pytest.raises(ValueError, match="repeated"):
        study.freeze(pairs, [a])
    with pytest.raises(ValueError, match="different_delegation_devices"):
        study.freeze([(a, replace(b, names=b.names[::-1]))], held)
    with pytest.raises(ValueError, match="contradictory"):
        study.freeze([(a, replace(b, family=a.family))], held)
    with pytest.raises(ValueError, match="invalid_delegation_split"):
        study.freeze([], held)
    with pytest.raises(ValueError, match="invalid_delegation_contract"):
        study.contract("a" * 64, "b" * 64, "c" * 64, "member")


@pytest.mark.parametrize("fault", ["stale", "other", "nan", "bool", "target", "preserved", "executed"])
def test_reject_unbound_or_invalid_evidence(study, data, plan, fault):
    _, (a, b), _ = data
    key = "c" * 64
    vote = study.Opinion(a.binding, key, 0.0)
    assert study.would_withhold(plan, a, vote, key)
    if fault == "stale":
        vote = replace(vote, contract="e" * 64)
    if fault == "other":
        vote = replace(vote, binding=b.binding)
    if fault == "nan":
        vote = replace(vote, margin=float("nan"))
    if fault == "bool":
        vote = replace(vote, margin=True)
    if fault == "target":
        plan["steps"][0]["device"] = "丙灯"
    if fault == "preserved":
        plan["preserve"] = ["丙灯"]
    if fault == "executed":
        plan["executed"] = True
    with pytest.raises(ValueError):
        study.would_withhold(plan, a, vote, key)


def test_untouched_proposals(study, plan):
    for p in (
        dict(plan, route="stop", steps=[]),
        dict(plan, route="read", steps=[dict(device="甲灯", operation="status")]),
        dict(plan, steps=plan["steps"][:1]),
        dict(plan, steps=[dict(s, operation="off") for s in plan["steps"]]),
        dict(plan, steps=[plan["steps"][0], dict(device="甲灯", operation="brightness", value=50)]),
    ):
        assert not study.would_withhold(p, None, None, None)
    assert not plan["executed"] and len(plan["steps"]) == 2


def test_opinion_is_bound_to_the_recorded_turn(study, data, tmp_path):
    import home_base_mixed_provider as provider

    from ldm.home_base_yeelight import from_snapshot
    from ldm.mentor import room_client

    source = tmp_path / "source.json"
    source.write_bytes(room_client.catalog_bytes())
    catalog = study.sha(source.read_bytes())
    parent = "e" * 64
    pairs, reserved, captures = data
    params = dict(parent=parent, catalog=catalog, split=study.freeze(pairs, reserved))
    model = study.train(pairs, reserved, captures[:4], **params)
    doc = provider.service.catalog(source, catalog)
    room = from_snapshot(doc["room"], doc["snapshot"], registered_scenes=tuple(doc["registered_scenes"]))
    text = "麻烦关筒灯，打开射灯"
    request = provider.service.packet(parent, catalog, text, **provider.FLAGS)
    example = study.dual.layout.identify(room, text)
    vector = (example.binding, captures[-1][1])
    plan = dict(
        schema="home.turn.experiment.v1",
        mode="advice",
        executed=False,
        inference_ms=4,
        request_binding="c" * 64,
        route="write",
        steps=[dict(device="射灯", operation="on"), dict(device="筒灯", operation="off")],
        preserve=[],
    )

    def recorded(scopes):
        return dict(
            schema=request["schema"],
            plan=plan,
            cloud=False,
            scheduled=False,
            planner_ms=6,
            batches=1,
            scope_batches=scopes,
            binding=provider.service.wire.digest([request, plan, 6, 1, scopes]),
        )

    def review(capture=vector, raw=text, answer=None):
        return study.review_recording(model, capture, request, answer or recorded(0), raw, source, **params)

    vote, veto = review()
    assert veto and vote.binding == example.binding and vote.margin < 0
    with pytest.raises(ValueError, match="different_request"):
        review(raw="请转告小李关筒灯，打开射灯")
    with pytest.raises(ValueError, match="wrong_exclusion_capture"):
        review(capture=captures[-1])
    with pytest.raises(ValueError, match="unbound_room_advice"):
        review(answer=dict(recorded(0), planner_ms=7))
    with pytest.raises(ValueError, match="unexpected_delegation_layout"):
        review(answer=recorded(1))
