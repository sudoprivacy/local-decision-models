"""No network, office data or real checkpoint is needed for the reviewer round trip."""

from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def example(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_review_kit as kit

    receipt = dict(
        schema=kit.preview.turn.VERSION,
        candidate={name: str(i) * 64 for i, name in enumerate(kit.replay.FILES)},
    )
    vocab = tuple(sorted("零一二三四五六七八九明亮"))

    def model(cls):
        return cls(vocab).eval()

    heads = {k: model(t) for k, t in kit._HEADS.items()}
    heads["revision"].revision_only = True
    options = dict(
        heads=heads,
        referee=model(kit.roles.RoleHead),
        power=model(kit.effects.EffectsHead),
        **{name: tuple(model(t) for _ in range(3)) for name, t in kit._PANELS.items()},
    )
    return kit, receipt, options


def test_bound_review_weights_are_sufficient_for_local_preview(example, monkeypatch, tmp_path):
    kit, receipt, models = example
    raw = kit.pack(receipt, **models)
    rng = kit.torch.random.get_rng_state()
    loaded = kit.restore(raw, kit.sha(raw), receipt)
    assert kit.torch.equal(rng, kit.torch.random.get_rng_state())
    assert loaded["heads"]["revision"].revision_only
    assert not loaded["heads"]["scope"].revision_only
    for key in models:

        def group(obj):
            if isinstance(obj, dict):
                return list(obj.values())
            return obj if isinstance(obj, tuple) else [obj]

        for src, dst in zip(group(models[key]), group(loaded[key]), strict=True):
            assert type(src) is type(dst) and not dst.training
            assert src.lookup == dst.lookup
            assert all(kit.torch.equal(a, b) for a, b in zip(src.parameters(), dst.parameters(), strict=True))
    rec = dict(
        room="琴房",
        text="壁灯别开",
        registered_rooms=["琴房"],
        snapshot=dict(devices=[dict(label="壁灯", product_type=3, state={})]),
    )
    qs = kit.preview.turn.questions(kit.preview.review.place.channel._input(rec), rec["text"])

    def score(batch):
        assert batch == [(x["state"], x["question"]) for x in qs]
        return [
            [int(key == code) for key in req["codes"]]
            for req, code in zip(qs, ["stop", "stop", "hold"], strict=True)
        ], 4

    monkeypatch.setattr(kit.replay, "runtime", lambda *args: score)
    run = kit.local(tmp_path / "model", tmp_path / "adapter", receipt, raw, kit.sha(raw))
    out = run(rec)["plan"]
    assert out["executed"] is False and out["route"] == "stop" and not out["steps"]


def test_changed_receipt_or_file_is_rejected_before_model_load(example, monkeypatch, tmp_path):
    kit, receipt, options = example
    monkeypatch.setattr(kit.replay, "runtime", lambda *args: pytest.fail("too early"))
    raw = kit.pack(receipt, **options)
    altered = deepcopy(receipt)
    altered["candidate"]["scoring_head.safetensors"] = "a" * 64
    for data, info, reason in [
        (raw, altered, "unmatched_review"),
        (raw[:-1], receipt, "untrusted_review"),
        (raw, dict(receipt, schema="different"), "adapter_schema"),
        (raw, dict(receipt, candidate={}), "invalid_review_adapter"),
    ]:
        with pytest.raises(ValueError, match=reason):
            kit.local(tmp_path, tmp_path, info, data, kit.sha(raw))


@pytest.mark.parametrize("error", ["extra", "missing", "dtype", "nan", "vocab", "shape"])
def test_structural_validation_even_with_matching_digest(example, error):
    kit, receipt, models = example
    data = kit.load(kit.pack(receipt, **models))
    key = next(k for k, v in data.items() if v.is_floating_point())
    if error == "extra":
        data["extra"] = kit.torch.ones(1)
    elif error == "missing":
        del data[key]
    elif error == "dtype":
        data[key] = data[key].half()
    elif error == "nan":
        data[key].fill_(float("nan"))
    elif error == "vocab":
        data["scope.vocab"] = data["scope.vocab"].flip(0)
    else:
        data[key] = data[key][:0]
    raw = kit.save(data)
    with pytest.raises(ValueError, match="review_layer|vocabulary"):
        kit.restore(raw, kit.sha(raw), receipt)


@pytest.mark.parametrize("error", ["mode", "training", "duplicated", "short", "misindexed"])
def test_reject_inconsistent_assets_at_pack_time(example, error):
    kit, receipt, models = example
    if error == "mode":
        models["heads"]["revision"].revision_only = False
    elif error == "training":
        models["referee"].train()
    elif error == "duplicated":
        models["scope"] = (models["scope"][0],) * 3
    elif error == "short":
        models["paired_place"] = models["paired_place"][1:]
    else:
        models["power"].lookup["一"] += 1
    with pytest.raises(ValueError, match="review|repeated_contrast"):
        kit.pack(receipt, **models)
