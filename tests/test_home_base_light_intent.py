"""Offline split, fit and identity checks on synthetic lighting contrasts."""

from pathlib import Path

import pytest
import torch


@pytest.fixture
def intent(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_light_intent as api

    return api


def test_only_audit_masks_device_names_and_numbers(intent):
    names = ["灯带", "灯带1", "角灯"]
    intent.check_split(["角灯开着"], ["角灯已经开着了"], names)
    for changed in ("灯带１请调至２０%", "灯带 1 请调至 20%", "灯带１，请调至２０％。"):
        with pytest.raises(ValueError, match="shared_intent_template"):
            intent.check_split(["角灯请调至30%"], [changed], names)
    with pytest.raises(ValueError, match="duplicate_intent_text"):
        intent.check_split(["开灯带", "开灯带"], ["关灯带"], names)
    with pytest.raises(ValueError, match="expected_registered_names"):
        intent.check_split(["开灯"], ["关灯"], [""])


def contrasts():
    n = 20
    return [f"合成说法{i}" for i in range(n)], [1, 0] * (n // 2)


@pytest.mark.parametrize("fault", ["odd", "duplicate", "same", "short", "bool", "empty"])
def test_invalid_contrasts(intent, fault):
    rows, labels = contrasts()
    if fault == "odd":
        rows.pop()
        labels.pop()
    elif fault == "duplicate":
        rows[2] = rows[1]
    elif fault == "same":
        labels[2] = labels[3]
    elif fault == "short":
        labels.pop()
    elif fault == "bool":
        labels[0] = True
    else:
        rows[0] = " "
    with pytest.raises(ValueError):
        intent.training_pin(rows, labels)


def test_fit_reload_lighting_only(intent, tmp_path):
    rows, labels = contrasts()
    training = intent.training_pin(rows, labels)
    kit = "a" * 64
    kwargs = dict(kit=kit, training=training, held=["另一组句子"], names=["吸顶灯"])
    observed = [intent.sha(intent.encoded(t)) for t in rows]
    kwargs["observed"] = observed[::-1]
    x = torch.randn((len(labels), 3, 3, 12), generator=torch.Generator().manual_seed(1062))
    x[:, :, :, 0] += torch.tensor(labels)[:, None, None] * 4
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with pytest.raises(ValueError, match="different_intent_training"):
            intent.fit(x, rows[::-1], labels, **kwargs)
        with pytest.raises(ValueError, match="shared_intent_template"):
            intent.fit(x, rows, labels, **(kwargs | dict(held=["合成说法100"])))
        with pytest.raises(ValueError, match="mismatched_intent_observations"):
            intent.fit(x, rows, labels, **(kwargs | dict(observed=observed[:-1] + observed[:1])))
        with pytest.raises(ValueError, match="invalid_intent_observations"):
            intent.fit(x[:-1], rows, labels, **kwargs)
        data = intent.fit(x.flip(0), rows, labels, **kwargs)
        expected = intent.layers.margins(intent.layers.fit(x, labels, kit=kit), x, kit=kit)
    finally:
        torch.set_num_threads(before)
    path = tmp_path / "offline.safetensors"
    path.write_bytes(data)
    meta = dict(digest=intent.sha(data), kit=kit, training=training)
    result = intent.Intent.load(path, **meta)
    assert result.margins(x) == pytest.approx(expected)
    for field in meta:
        with pytest.raises(ValueError):
            intent.Intent.load(path, **(meta | {field: "0" * 64}))
    with pytest.raises(ValueError, match="wrong_speech_metadata"):
        intent.runtime.readouts(path, meta["digest"], kit)
    with pytest.raises(ValueError, match="invalid_intent_digest"):
        intent.metadata(kit, "")


def test_full_turn_received_without_text_substitution(intent, monkeypatch):
    seen = []
    models = tuple()

    def check(engine, head, score, current, kit, text):
        assert current is models and kit == "b" * 64
        seen.append(text)
        return False

    monkeypatch.setattr(intent.runtime, "classify", check)
    text = "灯带１开到３５％，角灯先不要碰"
    assert not intent.Intent("b" * 64, models).classify(None, None, None, text)
    assert seen == [text]
