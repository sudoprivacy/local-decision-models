"""Offline serialization and selection invariants with synthetic weights only."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch


@pytest.fixture
def contact(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_contact_kit as kit

    core = kit.base
    vocab = tuple(sorted("零一二三四五六七八九合闸"))

    def model(cls):
        return cls(vocab).eval()

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(3621)
        heads = {name: model(kind) for name, kind in core._HEADS.items()}
        heads["revision"].revision_only = True
        original = dict(
            heads=heads,
            referee=model(core.roles.RoleHead),
            power=model(core.effects.EffectsHead),
            **{name: tuple(model(cls) for _ in range(3)) for name, cls in core._PANELS.items()},
        )
        inputs = dict(
            models=original,
            contact_scope=tuple(model(core.roles.RoleHead) for _ in range(2)),
            paired_place=tuple(model(core.spans.Tagger) for _ in range(3)),
            omission=model(core.spans.Tagger),
            contact_effects=model(core.effects.EffectsHead),
        )
    receipt = dict(
        schema=core.preview.turn.VERSION,
        candidate={name: str(i) * 64 for i, name in enumerate(core.replay.FILES)},
    )
    return kit, receipt, inputs


def test_contact_model_cannot_load_with_different_adapter_or_format(contact, monkeypatch, tmp_path):
    kit, receipt, inputs = contact
    raw = kit.pack(receipt, **inputs)
    digest = kit.sha(raw)
    changed = deepcopy(receipt)
    changed["candidate"]["scoring_head.safetensors"] = "b" * 64
    monkeypatch.setattr(
        kit.base.replay, "runtime", lambda *args: pytest.fail("before network initialization")
    )
    for data, d, rec in [(raw + b"x", digest, receipt), (raw, digest, changed)]:
        with pytest.raises(ValueError, match="untrusted_contact|unmatched_review"):
            kit.local(tmp_path / "base", tmp_path / "ad", rec, data, d)
    old = kit.base.pack(receipt, **inputs["models"])
    with pytest.raises(ValueError, match="unmatched_review"):
        kit.restore(old, kit.sha(old), receipt)
    with pytest.raises(ValueError, match="unmatched_review"):
        kit.base.restore(raw, digest, receipt)


@pytest.mark.parametrize(
    "issue", ["missing", "duplicate", "nan", "short", "direction", "role", "shape", "extra"]
)
def test_check_specialist_tensors_and_metadata(contact, issue):
    kit, receipt, inputs = contact
    if issue == "duplicate":
        inputs["contact_scope"] = (inputs["contact_scope"][0],) * 2
    elif issue == "direction":
        inputs["contact_effects"] = deepcopy(inputs["models"]["power"])
    elif issue == "short":
        inputs["paired_place"] = inputs["paired_place"][:2]
    elif issue == "role":
        inputs["contact_scope"][1].revision_only = True
    else:
        data = kit.load(kit.pack(receipt, **inputs))
        key = "channel_omission.embed.weight"
        if issue == "missing":
            del data["channel_scope_0.vocab"]
        elif issue == "nan":
            data[key].fill_(float("nan"))
        elif issue == "extra":
            data["unknown"] = torch.tensor(1)
        else:
            data[key] = data[key][1:]
        raw = kit.base.save(data)
        with pytest.raises(ValueError, match="review_layer|vocabulary"):
            kit.restore(raw, kit.sha(raw), receipt)
        return
    with pytest.raises(ValueError):
        kit.pack(receipt, **inputs)


def test_preserve_all_models_and_run_one_batch_per_request(contact, monkeypatch, tmp_path):
    kit, receipt, inputs = contact
    rng = torch.random.get_rng_state()
    raw = kit.pack(receipt, **inputs)
    loaded = kit.restore(raw, kit.sha(raw), receipt)
    assert torch.equal(rng, torch.random.get_rng_state())
    for name in ("contact_effects", "contact_scope", "paired_place", "omission"):
        for a, b in zip(
            (inputs[name] if type(inputs[name]) is tuple else [inputs[name]]),
            (loaded[name] if type(loaded[name]) is tuple else [loaded[name]]),
            strict=True,
        ):
            assert a.lookup == b.lookup and not b.training
            assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters(), strict=True))
    traces = []

    def score(rows):
        traces.append(rows)
        return [
            [int(k == code) for k in item["codes"]]
            for item, code in zip(questions, ["stop"] * (len(rows) - 1) + ["hold"], strict=True)
        ], 1

    monkeypatch.setattr(kit.base.replay, "runtime", lambda *args: score)
    preview = kit.local(tmp_path / "base", tmp_path / "ad", receipt, raw, kit.sha(raw))
    record = dict(
        room="试验间",
        registered_rooms=["试验间"],
        snapshot=dict(
            devices=[
                dict(label=name, product_type=kind, state=dict(channel_power={"1": False, "2": False}))
                for name, kind in [("东键", 13), ("西闸", 7)]
            ]
        ),
    )
    for text, paired in [("东键第1路断开，西闸第1路接通。都不用动了", True), ("东键第一路先不用做", False)]:
        source = record | dict(text=text)
        room = kit.base.preview.review.place.channel._input(source)
        questions = kit.base.preview.turn.questions(room, text)
        out = preview(source)
        assert traces[-1] == [(z["state"], z["question"]) for z in questions]
        assert out["trial"] == kit.preview.SCOPE_VERSION and out["paired_contacts"] is paired
        assert out["plan"]["executed"] is False and out["plan"]["route"] == "stop"
        assert not out["plan"]["steps"]
    assert len(traces) == 2
