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
    assert not intent.Intent("b" * 64, models, "c" * 64).classify(None, None, None, text)
    assert seen == [text]


def test_order_comparison_shares_one_observation(intent, monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace

    text = "灯带1先开再关，刚才说反了，先关再开，筒灯不动"
    a = intent.Intent("a" * 64, (1,), "b" * 64)
    b = intent.Intent("a" * 64, (2,), "c" * 64)
    calls = []
    sample = object()
    engine = SimpleNamespace(model=object(), template=SimpleNamespace(tokenizer=object()))

    @contextmanager
    def observe(model, head, tokenizer, rows):
        assert rows == [intent.speech.question(text)]
        calls.append("observe")
        yield [sample]

    def score(rows):
        assert rows == [intent.speech.question(text)]
        calls.append("score")
        return [[0.1, 0.9]], 1

    def margins(self, features):
        assert features is sample
        calls.append(self.training)
        return [0.01 if self is a else 0]

    monkeypatch.setattr(intent.layers, "observe", observe)
    monkeypatch.setattr(intent.Intent, "margins", margins)
    assert intent.compare_order(engine, None, score, text, general=a, order=b) == (True, False)
    assert calls == ["observe", "score", a.training, b.training]
    for wrong in (
        a,
        intent.Intent(b.kit, b.models, a.training),
        intent.Intent("d" * 64, b.models, b.training),
    ):
        with pytest.raises(ValueError, match="compatible"):
            intent.compare_order(engine, None, score, text, general=a, order=wrong)
    assert len(calls) == 4
    with pytest.raises(ValueError, match="invalid_speech_forward"):
        intent.compare_order(engine, None, lambda rows: ([[0.1, 0.3]], 1), text, general=a, order=b)
    assert calls[-1] == "observe"


def test_order_review_only_counts_the_trained_plan_shape(intent):
    def turn(text, steps, preserve, general=True, order=False):
        advice = dict(
            schema="home.turn.experiment.v1",
            mode="advice",
            executed=False,
            inference_ms=3,
            request_binding="a" * 64,
            steps=steps,
            preserve=preserve,
            route="write" if steps else "stop",
        )
        return text, dict(plan=advice, scheduled=False, cloud=False, scope_batches=0), general, order

    on = dict(device="射灯", operation="on")
    off = dict(device="筒灯", operation="off")
    level = dict(device="射灯", operation="brightness", value=35)
    rows = [
        turn("射灯开起来，筒灯别动", [on], ["筒灯"], order=True),
        turn("射灯先关再开，筒灯别动", [on], ["筒灯"]),
        turn("射灯开筒灯关", [on, off], []),
        turn("射灯调到35%，筒灯不变", [level], ["筒灯"]),
        turn("开射灯，筒灯别动，等一下，取消", [on], ["筒灯"], general=False, order=True),
        turn("先等等", [], [], order=True),
    ]
    assert intent.shadow_counts(iter(rows)) == dict(
        original=5, general=4, unrestricted_order=1, scoped_order=3
    )
    with pytest.raises(ValueError, match="observation"):
        intent.shadow_counts(rows * 2)
    with pytest.raises(ValueError, match="observation"):
        intent.shadow_counts([(*rows[0][:3], 1)])
    for invalid in ({"scheduled": True}, {"cloud": True}, {"scope_batches": False}):
        with pytest.raises(ValueError, match="order_advice"):
            intent.shadow_counts([("开灯", rows[0][1] | invalid, True, True)])
    rows[0][1]["plan"]["executed"] = True
    with pytest.raises(ValueError, match="invalid_advice"):
        intent.shadow_counts(rows)
