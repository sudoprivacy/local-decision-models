"""Exercise the private offline lamp package without a model, account or gateway."""

import home_base_lamp_package as bundle
import pytest
import torch
from home_base_lamp_context import CONTEXTS
from home_base_lamp_mention_train import Readouts
from home_base_lamp_mentions import ROLES, questions
from home_base_lamp_turn import Turn
from home_base_prepare import sha
from safetensors.torch import load, save

from ldm import home_base as h

NAMES = ("甲灯", "乙灯", "丙灯", "丁灯")
ROOM = h.Room("书房", tuple(h.Device(n, "lamp") for n in reversed(NAMES)))
ARGS = {"parent": "a" * 64, "catalog": NAMES}
TEXT = "乙灯保持现状，打开甲灯"


class Head(torch.nn.Module):
    def _readout_positions(self, indices, meta, length, device):
        return torch.arange(4), torch.zeros(4, dtype=torch.long)

    def forward(self, *args):
        return None


def records():
    return (
        torch.eye(4).unsqueeze(1),
        torch.zeros(4, 1, 8),
        {"n_options": [6] * 4, "record_index": list(range(4))},
    )


def zeros(*shape):
    return torch.zeros(*shape, dtype=torch.float64)


def checkpoint():
    named = zeros(8, 2)
    named[:2, 1] = 1
    named[2:4, 0] = 1
    roles = zeros(8, len(ROLES) - 1)
    roles[0, ROLES.index("on") - 1] = 1
    roles[1, ROLES.index("preserve") - 1] = 1
    lamps = Readouts(zeros(4), (named, zeros(2)), (roles, zeros(5)), (zeros(8, 6), zeros(6)))
    positive = zeros(len(CONTEXTS))
    positive[0] = 1
    action = zeros(2)
    action[1] = 1
    gate = Turn((zeros(4), zeros(4, len(positive)), positive), (zeros(4), zeros(4, 2), action))
    return bundle.serialize(lamps, gate, **ARGS)


def propose(raw):
    planner = bundle.restore(raw, sha(raw), **ARGS)
    head = Head()
    calls = []

    def score(batch):
        assert batch == questions(TEXT, NAMES)
        calls.append(batch)
        head(*records())
        return [None] * 4, 12.25

    plan = planner.propose(ROOM, TEXT, head=head, score=score)
    assert not head._forward_pre_hooks
    assert len(calls) == 1
    assert plan["executed"] is False and plan["mode"] == "advice"
    return plan


def test_offline_package_omits_aliases_and_unused_classifier():
    raw = checkpoint()
    assert all(n.encode() not in raw for n in NAMES)
    assert len(load(raw)) == 12 and all("joint" not in k for k in load(raw))
    result = propose(raw)
    assert result["route"] == "write" and result["preserve"] == ["乙灯"]
    assert result["steps"] == [{"device": "甲灯", "operation": "on"}]
    assert result["inference_ms"] == 12.25


@pytest.mark.parametrize(
    "failure", ["parent", "catalog", "digest", "centroid", "shape", "extra", "nan", "dtype", "contract"]
)
def test_wrong_checkpoint(failure):
    raw = checkpoint()
    state = load(raw)
    options = dict(ARGS)
    if failure == "parent":
        options["parent"] = "b" * 64
    if failure == "catalog":
        options["catalog"] = NAMES[::-1]
    if failure == "centroid":
        state["center"] = zeros(3, 1)
    if failure == "shape":
        state["role.weight"] = zeros(4, 5)
    if failure == "extra":
        state["joint"] = zeros(1)
    if failure == "nan":
        state["purpose.bias"][0] = torch.nan
    if failure == "dtype":
        state["immediate.weight"] = state["immediate.weight"].float()
    if failure == "contract":
        state["contract"][0] ^= 1
    raw = save(state)
    with pytest.raises(ValueError):
        bundle.restore(raw, sha(raw) if failure != "digest" else "0" * 64, **options)


@pytest.mark.parametrize("blocked", ["role", "membership", "immediate", "purpose", "discussion"])
def test_no_guess_from_uncertain_or_future_turn(blocked):
    state = load(checkpoint())
    if blocked in ("role", "membership"):
        state[blocked + ".weight"][1].zero_()
    elif blocked == "discussion":
        state["purpose.bias"][CONTEXTS.index("discussion")] = 2.0
    else:
        state[blocked + ".bias"].zero_()
    result = propose(save(state))
    assert result["route"] == "stop" and not result["steps"] and not result["preserve"]


@pytest.mark.parametrize("fault", ["missing", "duplicate", "throw", "reordered", "short", "bad_time"])
def test_one_forward_and_hook_cleanup(fault):
    raw = checkpoint()
    planner = bundle.restore(raw, sha(raw), **ARGS)
    head = Head()

    def score(_):
        values = records()
        if fault == "reordered":
            values[-1]["record_index"].reverse()
        if fault != "missing":
            head(*values)
        if fault == "duplicate":
            head(*values)
        if fault == "throw":
            raise RuntimeError("interrupted")
        return [None] * (3 if fault == "short" else 4), (-1 if fault == "bad_time" else 19)

    with pytest.raises((RuntimeError, ValueError)):
        planner.propose(ROOM, TEXT, head=head, score=score)
    assert not head._forward_pre_hooks


def resident(tmp_path):
    import json

    import home_base_lamp_service as lamp
    import home_base_room_service as service

    raw = checkpoint()
    head = Head()
    calls = []
    devices = [
        dict(label=f"色温灯{i}", display_name=name, product_type=3, state={})
        for i, name in enumerate(reversed(NAMES), 1)
    ]
    doc = dict(room="书房", registered_rooms=["书房"], snapshot=dict(devices=devices))
    path = tmp_path / "site.json"
    path.write_bytes(json.dumps(doc).encode())
    path.chmod(0o600)
    pin = sha(path.read_bytes())

    def score(batch):
        calls.append(batch)
        head(*records())
        return [None] * 4, 12.25

    session = lamp.build(path, pin, raw=raw, digest=sha(raw), head=head, score=score, **ARGS)

    def packet(text=TEXT):
        return service.packet(
            session.kit, pin, text, registered_names=True, lamp_sets=True, room_options=True
        )

    return session, packet, path, calls


def test_resident_uses_fresh_bound_questions_and_one_batch_per_request(tmp_path):
    import home_base_room_service as service

    session, packet, _, calls = resident(tmp_path)
    first, second = packet(), packet()
    assert first["kit"] == second["kit"] == session.key
    assert first["id"] != second["id"]
    answer = session.respond(first)
    fresh = session.respond(second)
    assert answer["plan"] == fresh["plan"]
    assert type(answer["plan"]["inference_ms"]) is int
    assert answer["plan"]["inference_ms"] == 12
    assert answer["plan"]["preserve"] == ["乙灯"]
    assert answer["plan"]["steps"] == [{"device": "甲灯", "operation": "on"}]
    assert answer["plan"]["executed"] is answer["scheduled"] is answer["cloud"] is False
    assert answer["batches"] == 1 and answer["scope_batches"] == 0
    assert calls == [questions(TEXT, NAMES)] * 2
    with pytest.raises(ValueError):
        service.unpack(second, answer)
    stopped = session.respond(packet("打开甲灯"))["plan"]
    assert stopped["route"] == "stop" and not stopped["steps"]


def test_resident_rejects_untrained_spelling_changed_session_and_changed_room(tmp_path):
    session, packet, path, calls = resident(tmp_path)
    with pytest.raises(ValueError, match="untrained_catalog_spelling"):
        session.respond(packet("打开色温灯4，乙灯保持现状"))
    with pytest.raises(ValueError):
        session.respond(dict(packet(), kit=ARGS["parent"]))
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="room_changed"):
        session.respond(packet())
    assert calls == []


@pytest.mark.parametrize(
    "change",
    [
        dict(schema="home.turn.experiment.v1"),
        dict(inference_ms=False),
        dict(inference_ms=-0.125),
        dict(inference_ms=float("nan")),
        dict(inference_ms=float("inf")),
        dict(executed=True),
        dict(request_binding="d" * 64),
        dict(preserve=[]),
        dict(preserve=["陌生灯"]),
        dict(steps=[dict(device="甲灯", operation="backlight_on")]),
        dict(
            steps=[
                dict(device="甲灯", operation="brightness", value=22),
                dict(device="乙灯", operation="brightness", value=77),
            ],
            preserve=[],
        ),
    ],
)
def test_resident_never_translates_unbound_or_out_of_scope_plans(change):
    import home_base_lamp_service as lamp

    original = propose(checkpoint())
    with pytest.raises(ValueError):
        lamp._translate(dict(original, **change), original["request_binding"], NAMES)
