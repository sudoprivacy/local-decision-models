"""Verify the two frozen reviewers cannot create, rewrite or partially pass a plan."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from safetensors.torch import save

from ldm.home_base_yeelight import _step


@pytest.fixture
def pair(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_effect_pair as pair

    def checkpoint(index, label, *, identical=False, nonfinite=False):
        chars = ("一", "闭")
        design = str(index) * 64
        metadata = dict(pair.weights._metadata(design, chars), version=pair.guard.VERSION)
        with torch.random.fork_rng(devices=[]):
            model = pair.guard.Effect(chars)
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
            model.output.bias[pair.guard.LABELS.index(label)] = 1 if identical else index
            if nonfinite:
                model.output.weight[0, 0] = float("nan")
        raw = save(model.state_dict(), metadata=metadata)
        path = tmp_path / f"ckpt{index}.safetensors"
        path.write_bytes(raw)
        return pair.Checkpoint(path, pair.sha(raw), design, chars)

    def case(text, steps, route="write", keep=()):
        record = dict(
            text=text,
            room="合成间",
            registered_rooms=["合成间"],
            snapshot=dict(
                devices=[
                    dict(label="门控", product_type=7, state={"channel_power": {"1": False, "2": True}}),
                    dict(label="吊灯", product_type=3, state={}),
                    dict(label="台灯", product_type=3, state={}),
                ]
            ),
        )
        audit = pair.guard.audit
        room = audit.preview._input(record)
        plan = dict(
            schema=audit.preview.turn.VERSION,
            mode="advice",
            executed=False,
            request_binding=audit.preview.turn.binding(room, text),
            route=route,
            steps=[_step(*step) for step in steps],
            preserve=list(keep),
        )
        return record, dict(
            trial=audit.coverage.PREVIEW_VERSION,
            record=audit.sha(audit.encoded(record)),
            plan=plan,
            explicit_preserve=list(keep),
            withdrawn=[],
        )

    return pair, checkpoint, case


@pytest.mark.parametrize("vote", ["close", "open", "other", "withhold"])
@pytest.mark.parametrize("swap", [False, True])
def test_both_directions_must_agree(pair, vote, swap):
    mod, checkpoint, case = pair
    refs = (checkpoint(1, "close"), checkpoint(2, vote))
    r, b = case("请闭合门控第1路", [("门控", "close:1")])
    original = deepcopy(b)
    calls = []

    def parent(source):
        assert source == r and source is not r
        calls.append(source)
        return b

    fn = mod.wrap(parent, refs[::-1] if swap else refs)
    result = fn(r)
    assert len(calls) == 1 and original == b and result.receipt is not b
    assert result.elapsed_ms >= 0 and len(result.binding) == 64 and len(result.findings) == 2
    if vote == "close":
        assert result.receipt == b
    else:
        plan = result.receipt["plan"]
        assert plan["route"] == "stop" and plan["steps"] == [] and plan["executed"] is False
        assert plan["abstained"] == "contact_effect_conflict"


@pytest.mark.parametrize("a,b", [("withhold", "other"), ("other", "withhold"), ("withhold", "withhold")])
@pytest.mark.parametrize("keep", [False, True])
def test_joint_objection_is_atomic(pair, a, b, keep):
    mod, checkpoint, case = pair
    steps = [("吊灯", "on")] if keep else [("吊灯", "on"), ("台灯", "off")]
    r, old = case("打开吊灯，台灯不动" if keep else "打开吊灯，关台灯", steps, keep=("台灯",) if keep else ())
    check = mod.build((checkpoint(1, a), checkpoint(2, b)))
    result = check(r, old)
    assert result.binding == check(r, old).binding
    if a == b:
        new = result.receipt
        assert new["plan"]["abstained"] == "language_effect_conflict"
        assert new["plan"]["preserve"] == new["explicit_preserve"] == new["plan"]["steps"] == []
        assert new["withdrawn"] == [] and new["plan"]["route"] == "stop"
    else:
        assert result.receipt == old


@pytest.mark.parametrize("route", ["read", "stop", "mentor", "inventory"])
def test_passive_result_is_untouched(pair, route, monkeypatch):
    mod, checkpoint, case = pair
    check = mod.build((checkpoint(1, "close"), checkpoint(2, "open")))
    r, b = case("看看台灯", [("台灯", "status")] if route == "read" else [], route=route)
    monkeypatch.setattr(mod.guard, "review", lambda *a: pytest.fail("should not rescore"))
    result = check(r, b)
    assert result.findings == () and result.receipt == b


@pytest.mark.parametrize(
    "fault", ["count", "design", "hash", "bytes", "metadata", "vocab", "duplicate", "nonfinite"]
)
def test_reject_invalid_checkpoints(pair, fault):
    mod, checkpoint, _ = pair
    a = checkpoint(1, "close")
    b = checkpoint(2, "close", identical=fault == "duplicate", nonfinite=fault == "nonfinite")
    if fault == "hash":
        b = replace(b, digest="0" * 64)
    if fault == "vocab":
        b = replace(b, chars=("灯",))
    if fault == "bytes":
        b.path.write_bytes(a.path.read_bytes())
    if fault == "metadata":
        b = replace(b, design="9" * 64)
    if fault == "design":
        b = a
    with pytest.raises(ValueError):
        mod.build((a,) if fault == "count" else (a, b))


@pytest.mark.parametrize("fault", ["wrong_turn", "not_preview", "identity", "mutation", "mixed"])
def test_validate_input_and_output(pair, fault):
    mod, checkpoint, case = pair
    r, b = case("关吊灯", [("吊灯", "off")])

    def propose(record):
        if fault == "wrong_turn":
            b["plan"]["request_binding"] = "wrong"
        if fault == "not_preview":
            b["plan"]["executed"] = True
        if fault == "identity":
            b["record"] = "other"
        if fault == "mutation":
            record["text"] = "开台灯"
        if fault == "mixed":
            mod._reason(("agree", "no_objection"))
        return b

    with pytest.raises(ValueError):
        mod.wrap(propose, (checkpoint(1, "other"), checkpoint(2, "other")))(r)
    assert r["text"] == "关吊灯"


def test_mixed_direction_review_uses_both_verified_checkpoints(pair):
    import home_base_mixed_review as mixed

    mod, checkpoint, case = pair
    record, _ = case("闭合门控第2路，台灯保持不变", [("门控", "close:2")], keep=["台灯"])
    room = mod.guard.audit.preview._input(record)
    first = checkpoint(1, "close")
    second = checkpoint(2, "other")
    pin, vote = mixed.bind("3" * 64, (first, second))
    assert vote(room, record["text"]) == ("close", "other")
    swapped, other = mixed.bind("3" * 64, (second, first))
    assert other(room, record["text"]) == ("other", "close")
    assert len({pin, swapped, mixed.bind("4" * 64, (first, second))[0]}) == 3
    for faulty in [(first,), (first, first), (first, replace(second, digest="0" * 64))]:
        with pytest.raises(ValueError):
            mixed.bind("3" * 64, faulty)
    with pytest.raises(ValueError):
        mixed.bind("not-a-kit", (first, second))
