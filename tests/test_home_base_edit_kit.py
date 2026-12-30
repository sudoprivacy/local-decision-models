"""Offline-only transfer, intent isolation and private batch contract."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from safetensors.torch import save


@pytest.fixture
def kit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_edit_kit as edits

    return edits


PIN = "d" * 64


def make(kit, tmp_path, **votes):
    w = kit.review
    entries = {}
    chars = ("一", "二")
    for i, (name, version) in enumerate(kit._SLOTS.items(), 1):
        design = f"{i:064x}"
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(i)
            model = w.roles.RoleHead(chars)
        label = votes.get(name, {w.VERSION: 1, w.KIND_VERSION: 2, w.DIRECTION_VERSION: 2}[version])
        with torch.no_grad():
            layer = model.choice[-1]
            layer.weight.zero_()
            layer.bias.zero_()
            if label is not None:
                layer.bias[label] = 20
        raw = save(
            model.state_dict(),
            metadata=dict(version=version, design=design, vocab=kit.sha(kit.encoded(chars))),
        )
        path = tmp_path / (name + ".safetensors")
        path.write_bytes(raw)
        entries[name] = (path, kit.sha(raw), design, chars)
    return entries


def row(kit):
    w = kit.review
    r = dict(
        room="书房",
        registered_rooms=["书房"],
        snapshot=dict(devices=[dict(product_type=3, label=n, state={}) for n in ("南灯", "北灯")]),
        text="打开北灯再关南灯，第一项撤回",
    )
    plan = dict(
        mode="advice",
        executed=False,
        route="write",
        schema=w.turn.VERSION,
        request_binding=w.turn.binding(w._input(r), r["text"]),
        steps=[dict(device="南灯", operation="off")],
        preserve=["北灯"],
        inference_ms=1,
    )
    return r, dict(trial=w.SCOPE_VERSION, record=kit.sha(kit.encoded(r)), plan=plan, review_ms=0)


@pytest.mark.parametrize(
    "overrides,route,withdrawn",
    [
        ({"order0": None}, "write", ["北灯"]),
        ({"kind2": None, "intent_kind2": None}, "write", []),
        ({"kind1": None, "intent_order0": 2, "intent_order2": 2}, "write", []),
        ({"order0": None, "intent_kind1": 3, "intent_kind2": 3, "kind0": 3}, "write", []),
        ({"kind0": 3, "kind1": 3, "kind2": 3}, "stop", []),
        ({"order0": 2, "order1": 2, "order2": 2}, "stop", []),
        ({"intent_kind1": None}, "write", ["北灯"]),
    ],
)
def test_frozen_action_and_separate_annotations(kit, tmp_path, monkeypatch, overrides, route, withdrawn):
    edits = tmp_path / "side"
    digest = kit.pack(edits, PIN, make(kit, tmp_path, **overrides))
    r, b = row(kit)
    original = deepcopy((r, b))
    calls = []

    def fake_submit(record):
        calls.append(record)
        return b

    monkeypatch.setattr(kit.core, "load", lambda *args: fake_submit)
    out = kit.load(None, None, PIN, edits, digest)(r)
    assert calls == [r] and original == (r, b)
    plan = out["plan"]
    assert plan["route"] == route and plan["executed"] is False
    assert out["withdrawn"] == withdrawn
    assert plan["preserve"] == out["explicit_preserve"] + withdrawn
    if route == "write":
        assert plan == b["plan"]
    else:
        assert not plan["steps"] and not plan["preserve"]


@pytest.mark.parametrize("issue", ["marker", "weight", "extra", "base", "digest", "runtime"])
def test_refuse_before_loading_base(kit, tmp_path, monkeypatch, issue):
    edits = tmp_path / "side"
    digest = kit.pack(edits, PIN, make(kit, tmp_path))
    pin = PIN
    if issue == "base":
        pin = "e" * 64
    elif issue == "runtime":
        monkeypatch.setattr(kit.review, "PREVIEW_VERSION", "altered")
    elif issue == "digest":
        digest = "0" * 64
    else:
        path = edits / {"marker": "edits.json", "weight": "kind0.safetensors", "extra": "more.py"}[issue]
        path.write_bytes(b"invalid")
    monkeypatch.setattr(kit.core, "load", lambda *args: pytest.fail("initialised model before verification"))
    with pytest.raises(ValueError):
        kit.load(None, None, pin, edits, digest)


@pytest.mark.parametrize("issue", ["same", "swap", "missing", "source", "vocab"])
def test_bad_sources_never_finish(kit, tmp_path, issue):
    entries = make(kit, tmp_path)
    if issue == "same":
        entries["intent_order2"] = entries["order1"]
    if issue == "swap":
        entries["direction0"], entries["kind2"] = entries["kind2"], entries["direction0"]
    if issue == "missing":
        entries.pop("kind1")
    if issue == "source":
        entries["order0"][0].write_bytes(b"bad")
    if issue == "vocab":
        entries["order1"] = (*entries["order1"][:3], ("甲",))
    edits = tmp_path / "side"
    with pytest.raises(ValueError):
        kit.pack(edits, PIN, entries)
    assert not (edits / "edits.json").exists()


def test_replay_checks_whole_batch_and_never_clobbers(kit, tmp_path, monkeypatch):
    edits = tmp_path / "side"
    digest = kit.pack(edits, PIN, make(kit, tmp_path))
    r, b = row(kit)
    source = tmp_path / "requests"
    out = tmp_path / "output"
    args = (tmp_path / "model", tmp_path / "base", PIN, edits, digest, source)
    inits = []

    def load(*args):
        inits.append(1)
        return lambda record: b

    monkeypatch.setattr(kit.core, "load", load)
    source.write_bytes((kit.encoded(r) + b"\n") * 2)
    report = kit.replay(*args, out)
    assert report["proposals"] == 2 and report["device_commands"] == 0
    assert r["text"] not in json.dumps(report, ensure_ascii=False)
    assert len(inits) == 1
    before = out.read_bytes()
    assert len(before.splitlines()) == 2
    with pytest.raises(ValueError):
        kit.replay(*args, out)
    assert out.read_bytes() == before
    with pytest.raises(ValueError):
        kit.replay(*args, edits / "out")
    source.write_bytes(kit.encoded(r) + b'\n{"text":"a","text":"b"}')
    with pytest.raises(ValueError, match="duplicate_field"):
        kit.replay(*args, tmp_path / "reject")
    assert not (tmp_path / "reject").exists()
    source.write_bytes(kit.encoded(r) + b"\n")
    b["plan"]["executed"] = True
    with pytest.raises(ValueError):
        kit.replay(*args, tmp_path / "reject")
    assert not (tmp_path / "reject").exists()
