"""Isolated sequence readout and room-advice integration, using synthetic devices."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch
from safetensors.torch import save


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_sequence_review as m

    return m


def test_load_exact_full_model(api, tmp_path):
    p = tmp_path / "study.safetensors"
    kit, train = "a" * 64, "b" * 64
    tensors = {
        f"{i}_{j}_{k}": torch.ones(shape, dtype=torch.float64)
        for i, classes in enumerate((11, 5, 2, 2, 2))
        for j in range(9)
        for k, shape in enumerate(((4,), (4, classes), (classes,)))
    }

    def put(penalty="1.0", **extra):
        meta = dict(kit=kit, training=train, version=api.seq.VERSION, direction_penalty=penalty)
        p.write_bytes(save(tensors | extra, metadata=meta))
        return dict(kit=kit, training=train, digest=api.sha(p.read_bytes()))

    good = put()
    study = api.load(p, **good)
    assert len(study.models) == 5 and all(len(b) == 9 for b in study.models)
    for option in ("training", "kit", "digest"):
        with pytest.raises(ValueError):
            api.load(p, **(good | {option: "f" * 64}))
    with pytest.raises(ValueError, match="metadata"):
        api.load(p, **put("0.01"))
    for bad in (
        torch.ones((4, 11)),
        torch.ones((4, 10)).double(),
        torch.zeros((4, 11)).double(),
        torch.full((4, 11), float("nan")).double(),
    ):
        with pytest.raises(ValueError, match="tensors"):
            api.load(p, **put(**{"0_7_1": bad}))
    with pytest.raises(ValueError, match="unexpected_sequence"):
        api.load(p, **put(unknown=torch.ones(2)))
    del tensors["3_5_2"]
    with pytest.raises(ValueError, match="invalid_sequence_tensors"):
        api.load(p, **put())


def test_sequence_endpoint_never_aliases_original_or_partially_installs(api):
    wire = api.runtime.protocol
    pins = tuple(c * 64 for c in "abcdef0")
    original = wire.lighting_key(*pins[:5])
    fresh = wire.sequence_key(*pins)
    assert original != fresh
    for i in range(7):
        assert fresh != wire.sequence_key(*pins[:i], "9" * 64, *pins[i + 1 :])
    with pytest.raises(ValueError, match="incomplete_sequence"):
        api.runtime.serve(
            None,
            None,
            None,
            pins[0],
            None,
            pins[1],
            None,
            pins[2],
            seconds=10,
            requests=1,
            reviews=Path("mock"),
            review_pin=pins[3],
            lighting_training=pins[4],
            sequence_digest=pins[5],
            sequence_training=pins[6],
        )


def sample():
    doc = dict(
        room="合成",
        snapshot={
            "devices": [
                dict(label=label, display_name=display, product_type=kind, state={})
                for label, display, kind in (
                    ("色温灯1", "灯带1", 3),
                    ("色温灯2", "灯带10", 3),
                    ("电机", "窗帘", 6),
                )
            ]
        },
        registered_rooms=["合成"],
    )
    base = dict(
        schema="home.turn.experiment.v1",
        mode="advice",
        executed=False,
        inference_ms=17,
        preserve=["灯带10"],
        steps=[dict(device="灯带1", operation="on")],
        route="write",
        request_binding="1" * 64,
    )
    return doc, base


@pytest.mark.parametrize(
    "opt",
    ["ordered", "other", "uncertain", "withdrawn", "direction", "swap", "disagree", "partial", "correct"],
)
def test_never_rewrite_a_goal_or_skip_disagreement(api, opt):
    doc, base = sample()
    expected = deepcopy(base)
    text = "请打开灯带1，灯带10不用调"
    names = ("灯带1", "灯带10")
    chosen = api.seq.Draft("single", *names, ("on",))
    seen = []

    def vote(room, t):
        seen.append(t)
        assert room.devices[2].kind == "curtain"
        if opt == "disagree":
            return api.seq.Comparison(chosen, api.seq.Draft("other"), chosen)
        if opt == "partial":
            return api.seq.Comparison(chosen, chosen, None)
        if opt == "direction":
            z = api.seq.Draft("single", *names, ("off",))
        elif opt == "swap":
            z = api.seq.Draft("single", *names[::-1], ("on",))
        elif opt == "ordered":
            z = api.seq.Draft("ordered", *names, ("off", "on"))
        elif opt == "correct":
            z = chosen
        else:
            z = api.seq.Draft(opt)
        return api.seq.Comparison(z, z, z)

    def ask(pin):
        wrapped = api.wrap(lambda s, r: (base, 1, 0), vote, pin)
        plan, n, scopes = wrapped(doc, dict(doc, text=text))
        assert n == 1 and scopes == 0
        assert plan["inference_ms"] >= 17 and not plan["executed"]
        assert plan["request_binding"] != base["request_binding"]
        if opt == "correct":
            assert (
                plan["route"] == "write"
                and plan["steps"] == base["steps"]
                and plan["preserve"] == base["preserve"]
            )
        else:
            assert plan["route"] == "stop" and plan["steps"] == plan["preserve"] == []
            assert plan["abstained"] == "sequence_conflict"
        return plan["request_binding"]

    assert ask("a" * 64) == ask("a" * 64) != ask("b" * 64)
    assert seen == [text] * 3 and base == expected


def test_off_scope_cannot_trigger_a_partial_action(api):
    doc, base = sample()

    def never(*_):
        pytest.fail("no applicable language question")

    def wrapped(plan, group=0):
        return api.wrap(lambda s, r: (plan, 1, group), never, "c" * 64)

    for text in ("开灯带1", "开灯带10", "开灯带1，灯带10不动，窗帘也关上"):
        result, _, _ = wrapped(base)(doc, dict(doc, text=text))
        assert result["route"] == "stop" and result["abstained"] == "sequence_scope"
    for patch, scope in (
        (dict(route="stop", steps=[], preserve=[]), 0),
        (dict(route="mentor", steps=[], preserve=[]), 0),
        (dict(steps=[dict(device="灯带1", operation="brightness", value=56)]), 0),
        (dict(preserve=[]), 0),
        (dict(), 1),
    ):
        plan = base | patch
        assert wrapped(plan, scope)(doc, dict(doc, text="灯带1开，灯带10照旧")) == (plan, 1, scope)


def test_returned_decision_is_bound_after_alias_resolution(api, tmp_path):
    doc, base = sample()
    data = api.encoded(doc)
    source = tmp_path / "catalog.json"
    source.write_bytes(data)
    digest = api.sha(data)
    kit = "d" * 64
    options = dict(registered_names=True, lamp_sets=True, room_options=True)
    service = api.service
    key = service.session_key(kit, digest, **options)
    request = service.packet(kit, digest, "色温灯1开，灯带10不动", **options)

    def propose(s, r):
        assert r["snapshot"]["devices"][0]["display_name"] == "色温灯1"
        return dict(base, steps=[dict(device="色温灯1", operation="on")]), 1, 0

    def ask(room, text):
        assert text == request["text"]
        d = api.seq.Draft("single", "色温灯1", "灯带10", ("on",))
        return api.seq.Comparison(d, d, d)

    target = service.responder(
        key, source, digest, api.wrap(propose, ask, "e" * 64), registered_names=True, lamp_sets=True
    )
    answer = target(request)
    assert service.unpack(request, answer)["plan"]["steps"] == base["steps"]
    with pytest.raises(ValueError):
        service.unpack(dict(request, text="色温灯1关，灯带10不动"), answer)
