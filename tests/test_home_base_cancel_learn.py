"""Frozen-model and local binding checks for offline cancellation review."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_cancel_learn

    return home_base_cancel_learn


@pytest.fixture
def fit_data(lab):
    keys = [lab.sha(lab.encoded(i)) for i in range(8)]
    labels = [[i, k, lab.KINDS[i % 4]] for i, k in enumerate(keys)]
    h = torch.eye(8).reshape(8, 1, 8).repeat(1, 5, 1)
    return h, keys, labels, dict(parent="a" * 64, training=lab.sha(lab.encoded(labels)))


def test_learn_and_evaluate_after_reload(lab, fit_data, tmp_path):
    import home_base_readout_pack as pack

    h, keys, labels, cfg = fit_data
    models = lab.fit(h, labels, keys, **cfg)
    assert set(models) == {"cancel", "specified", "on"}
    restored = {}
    for name, m in models.items():
        p = tmp_path / f"{name}.safetensors"
        p.write_bytes(pack.serialize(m))
        restored[name] = pack.restore(
            p, lab.sha(p.read_bytes()), lab.contract(cfg["parent"], cfg["training"], name)
        )
    decisions = lab.evaluate(restored, h, keys, **cfg)
    assert decisions == lab.evaluate(models, h, keys, **cfg)
    assert [x.direction for x in decisions] == [None, "none", "on", "off"] * 2
    for mismatch in ("parent", "training"):
        with pytest.raises(ValueError):
            lab.evaluate(models, h, keys, **dict(cfg, **{mismatch: "e" * 64}))
    with pytest.raises(ValueError):
        lab.evaluate(dict(models, on=models["specified"]), h, keys, **cfg)


def test_training_rejects_identity_and_layout_errors(lab, fit_data):
    h, keys, labels, cfg = fit_data
    for data, bindings in ((h, keys[::-1]), (h[:-1], keys), (h[:, 1:, :], keys), (h * float("inf"), keys)):
        with pytest.raises(ValueError):
            lab.fit(data, labels, bindings, **cfg)
    for item in (
        [1, keys[0], "on"],
        [False, keys[0], "none"],
        [0, keys[1], "off"],
        [0, keys[0], "unexpected"],
    ):
        bad = [item, *labels[1:]]
        with pytest.raises(ValueError):
            lab.fit(h, bad, [r[1] for r in bad], parent=cfg["parent"], training=lab.sha(lab.encoded(bad)))
    with pytest.raises(ValueError):
        lab.fit(h, labels, keys, **dict(cfg, training="f" * 64))


def test_indeterminate_or_invalid_scores(lab):
    q = lab.Review("d" * 64, 1.0, 1.0, 1.0)
    for kw in (dict(cancel=0.0), dict(specified=0.0), dict(on=0.0)):
        assert replace(q, **kw).direction is None
    for kw in (dict(binding=""), dict(cancel=float("nan")), dict(on=True), dict(specified=float("inf"))):
        with pytest.raises(ValueError):
            replace(q, **kw)


@pytest.mark.parametrize(
    "intent,order,ref,power,timing,allowed",
    [
        ("cancel", "none", "name", "none", "now", True),
        ("query", "none", "name", "none", "now", False),
        ("cancel", "first", "name", "none", "now", False),
        ("cancel", "none", "latest", "none", "now", False),
        ("cancel", "none", "name", "off", "now", False),
        ("cancel", "none", "name", "none", "later", False),
    ],
)
def test_learned_direction_never_substitutes_another_lamp(lab, intent, order, ref, power, timing, allowed):
    import home_base_cancel_review as review

    from ldm import home_base as home

    room = home.Room("测", tuple(home.Device(n, "lamp") for n in ("甲灯", "乙灯")))
    text = "甲灯"
    tasks = (lab.Task("甲灯", False, 1), lab.Task("乙灯", True, 1), lab.Task("甲灯", True, 1))
    rows = lab.reference.batch(text, tasks)
    p = [
        [float(n == code) for n in r["codes"]]
        for r, code in zip(rows, (intent, order, ref, power, timing), strict=True)
    ]
    votes = lab.Review(lab.sha(lab.encoded(rows)), 1.0, 1.0, 1.0)
    result = review.compare(text, tasks, room, p, votes)
    assert result["learned"] == (3 if allowed else 0)
    assert result["veto"] == 0
    assert not review.compare(text, tasks[:2], room, p, votes)["learned"]
    assert not review.compare(text, tasks, room, p, replace(votes, cancel=-1.0))["learned"]
    with pytest.raises(ValueError):
        review.compare("乙灯", tasks, room, p, votes)


@pytest.fixture
def context_net(lab):
    import home_base_cancel_context as context

    triples = [[prefix + op + "\0" for op in ("a", "b", "c")] for prefix in ("X", "Y", "Z")]
    return context.fit(triples, held={"h\0"}, training=lab.sha(lab.encoded(triples)))


def test_contrastive_projection_and_leakage_checks(lab, context_net):
    import home_base_cancel_context as context

    from ldm import home_base as home

    room = home.Room("测试房", (home.Device("灯带1", "lamp"), home.Device("灯带10", "lamp")))
    assert context.mask(room, "前灯带1后") == context.mask(room, "前灯带10后") == "前\0后"
    assert context.mask(room, "灯带10灯带1") is None
    assert context.mask(room, "灯带11") is None
    assert tuple(context_net.direction("X" + k + "\0") for k in "abc") == context.CLASSES
    for triple in (["a\0", "b\0", "c\0"], ["a\0", "a\0", "d\0"], ["a\0", "b\0", "d"], ["a\0", "b\0"]):
        with pytest.raises(ValueError):
            context.fit([triple], held={"c\0"}, training=lab.sha(lab.encoded([triple])))


@pytest.fixture
def trial_bundle(lab, fit_data, context_net, tmp_path):
    import home_base_cancel_context as context
    import home_base_readout_pack as pack

    h, keys, labels, cfg = fit_data

    def checkpoint(name, m):
        b = pack.serialize(m)
        (tmp_path / (name + ".private.safetensors")).write_bytes(b)
        return lab.sha(b)

    pins = [checkpoint(name, m) for name, m in zip(context.CLASSES, context_net.models, strict=True)]
    manifest = lab.encoded([context_net.training, context_net.vocabulary, pins])
    (tmp_path / "heads.private.json").write_bytes(manifest)
    models = lab.fit(h, labels, keys, **cfg)
    heads = {k: checkpoint("role-" + k, m) for k, m in models.items()}
    return tmp_path, dict(cfg, heads=heads, wording_digest=lab.sha(manifest))


@pytest.mark.parametrize(
    "bad", ["heads.private.json", "role-on.private.safetensors", "none.private.safetensors"]
)
def test_single_batch_package_rejects_changed_bytes(lab, trial_bundle, bad):
    import home_base_cancel_trial as trial

    root, meta = trial_bundle
    trial.load(root, **meta)
    f = root / bad
    f.write_bytes(f.read_bytes() + b"!")
    with pytest.raises(ValueError):
        trial.load(root, **meta)


def test_capture_exactly_once_even_with_scorer_exception(lab, trial_bundle, fit_data):
    from dataclasses import asdict

    import home_base_cancel_trial as trial

    from ldm import home_base as home

    class Head(torch.nn.Module):
        def forward(self, *args):
            return None

        def _readout_positions(self, indices, meta, width, device):
            return torch.arange(5), torch.zeros(5, dtype=torch.long)

    head = Head()
    root, meta = trial_bundle
    runtime = trial.load(root, **meta)
    text = "Xb甲灯"
    tasks = (lab.Task("甲灯", False, 10), lab.Task("甲灯", True, 15))
    room = home.Room("测试房", (home.Device("甲灯", "lamp"),))
    rows = lab.reference.batch(text, tasks)
    p = [
        [float(code == k) for k in r["codes"]]
        for r, code in zip(rows, ("cancel", "none", "name", "none", "now"), strict=True)
    ]

    def scorer(items):
        assert items == [(q["state"], q["question"]) for q in rows]
        for _ in range(count):
            head(
                fit_data[0][2].unsqueeze(1),
                torch.zeros(5, 1, 8),
                dict(record_index=list(range(5)), n_options=list(map(len, p))),
            )
        if count == -1:
            raise RuntimeError("scorer")
        return p, 12.4

    for count in (0, 2, -1, 1):
        if count == 1:
            result = runtime.advise(text, tasks, room, head=head, score=scorer)
            assert not result.executed and asdict(result) == {"position": 2, "scoring_ms": 12}
        else:
            with pytest.raises(RuntimeError if count == -1 else ValueError):
                runtime.advise(text, tasks, room, head=head, score=scorer)
        assert not head._forward_pre_hooks
