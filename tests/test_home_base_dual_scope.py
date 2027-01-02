from dataclasses import replace
from pathlib import Path

import pytest
import torch


@pytest.fixture
def dual(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_dual_scope as check

    num = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield check
    finally:
        torch.set_num_threads(num)


@pytest.fixture
def row(dual):
    return dual.layout.Example("a" * 64, ("甲灯", "乙灯"), "1" * 64)


@pytest.fixture
def plan():
    return dict(
        schema="home.turn.experiment.v1",
        mode="advice",
        executed=False,
        route="write",
        inference_ms=5,
        steps=[dict(device="甲灯", operation="off"), dict(device="乙灯", operation="on")],
        preserve=[],
        request_binding="f" * 64,
    )


@pytest.mark.parametrize("field", ["review", "first", "second"])
@pytest.mark.parametrize("score", [0.0, -1.0])
def test_veto_removes_the_entire_plan(dual, row, plan, field, score):
    voice = dual.Opinion(row.binding, 0.8, 0.3, 0.1)
    pin = "2" * 64
    assert dual.screen(plan, row, voice, pin) is plan
    stopped = dual.screen(plan, row, replace(voice, **{field: score}), pin)
    assert stopped["route"] == "stop" and stopped["steps"] == [] and stopped["preserve"] == []
    assert stopped["executed"] is False and stopped["abstained"] == "unconfirmed_dual_scope"
    assert stopped["request_binding"] != plan["request_binding"] and len(plan["steps"]) == 2
    assert dual.screen(stopped, row, voice, pin) is stopped


@pytest.mark.parametrize(
    "fault", ["lamp", "foreign_vote", "no_vote", "not_finite", "executed", "bool", "digest"]
)
def test_reject_ambiguous_evidence(dual, row, plan, fault):
    voice = dual.Opinion(row.binding, 0.8, 0.3, 0.1)
    pin = "2" * 64
    if fault == "lamp":
        plan["steps"][1]["device"] = "别处的灯"
    if fault == "foreign_vote":
        voice = replace(voice, binding="0" * 64)
    if fault == "no_vote":
        voice = None
    if fault == "not_finite":
        voice = replace(voice, first=float("nan"))
    if fault == "executed":
        plan["executed"] = True
    if fault == "bool":
        voice = replace(voice, review=True)
    if fault == "digest":
        pin = "unknown"
    with pytest.raises(ValueError):
        dual.screen(plan, row, voice, pin)


def test_unrelated_plans_unchanged(dual, plan):
    for p in (
        dict(plan, steps=plan["steps"][:1], preserve=["乙灯"]),
        dict(plan, route="mentor", steps=[]),
        dict(plan, steps=[plan["steps"][0], dict(device="乙灯", operation="brightness", value=50)]),
    ):
        assert dual.screen(p, None, None, None) is p


def test_bound_training(dual, row, tmp_path):
    samples = [replace(row, binding=f"{i:064x}") for i in range(6)]
    values = [(1, 1), (1, 0), (0, 1), (0, 0), (0, 1), (0, 0)]
    labels = []
    vectors = []
    for r, (a, b) in zip(samples, values, strict=True):
        active = tuple(n for n, bit in zip(r.names, (a, b), strict=True) if bit)
        labels.append((r.binding, active))
        v = torch.zeros(4, 4096)
        v[:, 0] = torch.tensor([1, a, b, min(a, b)])
        vectors.append((r.binding, v))
    pin = dual.training_digest(samples, labels)
    cfg = dict(parent="b" * 64, catalog="1" * 64, training=pin)
    models = dual.train(samples, labels, vectors, **cfg)
    got = dual.opinions(models, samples, vectors, **cfg)
    assert [(v.review > 0, v.first > 0, v.second > 0) for v in got] == [
        (bool(a and b), bool(a), bool(b)) for a, b in values
    ]
    pins = {}
    for arm, m in models.items():
        data = dual.pack.serialize(m)
        (tmp_path / (arm + ".private.safetensors")).write_bytes(data)
        pins[arm] = dual.sha(data)
    digest = dual.release(**cfg, pins=pins)
    restored = dual.restore(tmp_path, digest, **cfg, pins=pins)
    assert dual.opinions(restored, samples, vectors, **cfg) == got
    with pytest.raises(ValueError):
        dual.restore(tmp_path, digest, **dict(cfg, parent="c" * 64), pins=pins)
    with pytest.raises(ValueError):
        dual.train(samples, labels[::-1], vectors, **cfg)
    with pytest.raises(ValueError):
        dual.train(samples, labels, vectors[::-1], **cfg)
    with pytest.raises(ValueError):
        dual.training_digest(samples, [(samples[0].binding, row.names[::-1]), *labels[1:]])


def test_observe_one_bound_batch_only(dual, row, monkeypatch):
    head = torch.nn.Identity()
    batch = [({}, dict(options=["yes", "no"])) for _ in range(4)]
    entry = replace(row, binding=dual.sha(dual.encoded(batch)))
    monkeypatch.setattr(dual.features, "_capture", lambda m, args, sizes: args[0])
    v = torch.ones(4, 4096)
    with dual.capture(head, batch, entry) as saved:
        assert head(v) is v
    assert saved[0][0] == entry.binding and saved[0][1] is v
    with pytest.raises(ValueError, match="missing_or_changed"):
        with dual.capture(head, batch, entry):
            pass
    with pytest.raises(ValueError, match="duplicate_dual_forward"):
        with dual.capture(head, batch, entry):
            head(v)
            head(v)
    with pytest.raises(ValueError, match="wrong_dual_questions"):
        with dual.capture(head, batch, row):
            pass
    assert not head._forward_pre_hooks


@pytest.mark.parametrize("case", ["pass", "decline", "wrong_batch", "skipped", "single", "other", "delayed"])
def test_same_batch_wrapper(dual, plan, monkeypatch, case):
    from ldm.home_base_yeelight import from_snapshot

    source = dict(
        room="测试间",
        snapshot=dict(devices=[dict(label=name, product_type=3, state={}) for name in ("甲灯", "乙灯")]),
    )
    record = dict(source, text="打开乙灯" if case == "single" else "关闭甲灯，打开乙灯")
    room = from_snapshot(source["room"], source["snapshot"])
    if case == "single":
        plan = dict(plan, steps=[plan["steps"][1]])
        batch = []
    else:
        rows = dual.layout.audit.final_state_questions(room, record["text"])
        batch = dual.layout.pair._context([(r["state"], r["question"]) for r in rows], room, record["text"])
    if case in ("wrong_batch", "other"):
        batch = batch[:2]
    if case == "other":
        plan = dict(plan, steps=[plan["steps"][0], dict(device="乙灯", operation="brightness", value=60)])
    if case == "delayed":
        plan = dict(plan, route="mentor", steps=[])
    score_calls = []
    read_calls = []
    head = torch.nn.Identity()
    monkeypatch.setattr(dual.features, "_capture", lambda m, args, s: args[0])

    def score(rows):
        score_calls.append(rows)
        return head(torch.zeros(4, 4096))

    def build(score):
        def propose(src, req):
            if case != "skipped":
                score(batch)
            return plan, 1, 0

        return propose

    def read(entries, features):
        read_calls.append(entries)
        assert features[0][0] == entries[0].binding
        return [dual.Opinion(entries[0].binding, 1.0, 1.0, -1.0 if case == "decline" else 1.0)]

    guarded = dual.wrap(build, score, head, read, digest="c" * 64)
    if case in ("wrong_batch", "skipped"):
        with pytest.raises(ValueError, match="missing_dual_power_observation"):
            guarded(source, record)
    else:
        new, number, scopes = guarded(source, record)
        assert (number, scopes) == (1, 0)
        if case == "decline":
            assert new["route"] == "stop" and not new["steps"]
        else:
            assert new is plan
    assert len(score_calls) == int(case != "skipped")
    assert len(read_calls) == int(case in ("pass", "decline"))
    assert not head._forward_pre_hooks
