"""Local direction checks consume invented rooms and synthetic score vectors."""

from copy import deepcopy
from pathlib import Path

import pytest

from ldm.home_base import Decision, Device, Room

A, B = "柜前灯", "顶灯"
ROOM = Room("阁楼", (Device(A, "lamp"), Device(B, "lamp"), Device("墙灯", "lamp")))
TEXT = "关柜前灯，开顶灯，只做后一个"
KEEP = Decision("write", ((B, "on"),), (A,))


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_direction_preview as d

    return d


def scores(d, code):
    indices = d.effects.labels(code)
    return tuple(
        tuple(float(i == j) for i in range(size)) for j, size in zip(indices, (9, 4, 4), strict=True)
    )


def test_wrong_direction_and_wrong_lamp_are_different(module):
    p = module.effects.power
    for n, pair in enumerate(p.PAIRS):
        status = module.compare(ROOM, TEXT, KEEP, scores(module, n))
        if pair == ("preserve", "on"):
            assert status == "agree"
        elif pair == ("preserve", "off"):
            assert status == "direction_conflict"
        else:
            assert status == "scope_conflict"
    assert module.compare(ROOM, TEXT, KEEP, scores(module, p.OTHER)) == "other_effect"


def test_low_confidence_is_distinct_from_other_and_disagreement(module):
    other = scores(module, 8)
    op = scores(module, 6)
    assert module.compare(ROOM, TEXT, KEEP, (op[0], *other[1:])) == "unconfirmed"
    assert module.compare(ROOM, TEXT, KEEP, (other[0], other[1], (0.1, 0, 0, 0.9))) == "unconfirmed"
    with pytest.raises(ValueError):
        module.compare(ROOM, TEXT, KEEP, (op[0], op[1], (float("nan"), 0, 0, 1)))


def test_eligibility_does_not_expand_or_partially_check_operations(module):
    for d in (
        Decision("stop"),
        Decision("mentor"),
        Decision("read", ((B, "status"),), (A,)),
        Decision("write", ((B, "brightness:25"),), (A,)),
        Decision("write", (("墙灯", "on"),)),
    ):
        assert not module.eligible(ROOM, TEXT, d)
    with pytest.raises(ValueError, match="incomplete"):
        module.eligible(ROOM, TEXT, Decision("write", KEEP.steps))
    with pytest.raises(ValueError, match="not_named"):
        module.compare(ROOM, TEXT, Decision("stop"), scores(module, 0))


def setup(d):
    record = dict(
        room="阁楼",
        registered_rooms=["阁楼"],
        text=TEXT,
        snapshot=dict(devices=[dict(label=w.name, product_type=3, state={}) for w in ROOM.devices]),
    )
    src = dict(
        trial=d.prior.VERSION,
        record=d.sha(d.encoded(record)),
        plan=dict(
            request_binding=d.prior.place.channel.turn.binding(ROOM, TEXT),
            route="write",
            mode="advice",
            executed=False,
            steps=[dict(device=B, operation="on")],
            preserve=[A],
        ),
    )
    net = d.effects.EffectsHead(tuple(sorted("零一二三四五六七八九"))).eval()
    return record, src, net


@pytest.mark.parametrize("veto", [False, True])
def test_wrap_one_prior_run_and_clear_everything_on_conflict(module, monkeypatch, veto):
    item, src, net = setup(module)
    origin = deepcopy(src)
    calls = []
    seen = []

    def predict(rows):
        seen.extend(rows)
        return [scores(module, 7)]

    monkeypatch.setattr(net, "predict", predict)

    def one(record):
        calls.append(record)
        return src

    run = module.build(one, net, veto_only=veto)
    out = run(item)
    assert calls == [item] and src == origin
    assert seen == [module.effects.encode(ROOM, TEXT)]
    assert out["power_verdict"] == "direction_conflict"
    assert out["plan"]["steps"] == out["plan"]["preserve"] == []
    assert out["plan"]["route"] == "stop" and out["plan"]["executed"] is False
    src["plan"].update(route="mentor", steps=[], preserve=[])
    assert run(item)["plan"] == src["plan"] and len(seen) == 1
    src["plan"]["executed"] = True
    with pytest.raises(ValueError, match="expected_offline"):
        run(item)


def test_veto_trial_never_turns_uncertainty_into_an_action(module, monkeypatch):
    item, src, net = setup(module)
    probabilities = (scores(module, 0)[0], *scores(module, 8)[1:])
    monkeypatch.setattr(net, "predict", lambda rows: [probabilities])
    a = module.build(lambda _: src, net)(item)
    b = module.build(lambda _: src, net, veto_only=True)(item)
    assert a["trial"] != b["trial"]
    assert a["plan"]["route"] == "stop" and b["plan"] == src["plan"]
    assert a["power_verdict"] == b["power_verdict"] == "unconfirmed"
    src["plan"]["request_binding"] = "different"
    with pytest.raises(ValueError, match="mismatched"):
        module.build(lambda _: src, net)(item)


def test_only_frozen_numerically_complete_model_is_accepted(module):
    item, src, net = setup(module)
    with pytest.raises(ValueError):
        module.build(None, net, veto_only=1)
    with pytest.raises(ValueError):
        module.build(None, net.train())
    with pytest.raises(ValueError):
        module.build(None, module.effects.EffectsHead(("一",)).eval())


SILENT = (0.6, 0.2, 0.1, 0.1)
CANCEL = (0.91, 0.03, 0.03, 0.03)
FIRST = (0.02, 0.94, 0.02, 0.02)
SECOND = (0, 0, 1, 0)
TIE = (0.5, 0.5, 0, 0)


def test_offline_scope_comparison_treats_cancellation_separately(module):
    def outcome(*rows):
        return module.audit_votes(2, rows, direction="not_applicable")

    assert outcome(CANCEL, SILENT, FIRST) == "cancel"
    assert outcome(SILENT, SILENT, SILENT) == "no_objection"
    assert outcome(CANCEL, TIE, SECOND) == "no_objection"
    assert outcome(FIRST, SECOND, FIRST) == "no_objection"
    assert outcome(FIRST, FIRST, TIE) == "no_objection"
    assert outcome(FIRST, FIRST, FIRST) == "scope"
    assert outcome(SECOND, SECOND, SECOND) == "no_objection"


def test_offline_direction_comparison_checks_the_whole_proposal(module):
    votes = (SECOND, SECOND, SECOND)
    assert module.audit_votes(2, votes, direction="direction_conflict", support=1) == "opposite"
    for name in ("agree", "scope_conflict", "other_effect", "unconfirmed"):
        assert module.audit_votes(2, votes, direction=name, support=0.5) == "low"
        assert module.audit_votes(2, votes, direction=name, support=0.51) == "no_objection"


@pytest.mark.parametrize(
    "mask, votes, verdict, support",
    [
        (1, (FIRST, SECOND), "agree", 0.8),
        (True, (FIRST,) * 3, "agree", 0.8),
        (0, (FIRST,) * 3, "agree", 0.8),
        (1, (CANCEL, CANCEL, (1, 1, 0, 0)), "agree", 0.8),
        (1, (FIRST,) * 3, "agree", True),
        (1, (FIRST,) * 3, "agree", None),
        (1, (FIRST,) * 3, "agree", float("nan")),
        (1, (FIRST,) * 3, "not_applicable", 1),
        (1, (FIRST,) * 3, "unknown", 0.8),
    ],
)
def test_no_partial_audit_with_invalid_votes(module, mask, votes, verdict, support):
    with pytest.raises(ValueError):
        module.audit_votes(mask, votes, direction=verdict, support=support)
