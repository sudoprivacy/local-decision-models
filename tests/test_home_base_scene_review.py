"""Omission review is bounded to one registered scene and two independently pinned taggers."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ldm import home_base as home


@pytest.fixture
def guard(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_scene_review

    return home_base_scene_review


@pytest.fixture
def room():
    return home.Room("房间", (home.Device("回家", "scene"), home.Device("玄关灯", "lamp")))


@pytest.fixture
def pair(guard, tmp_path):
    chars = ("执", "行")
    rows = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(932)
        for i in range(2):
            model = guard.spans.Tagger(chars).eval()
            blob = guard.archive.serialize(model, design="a" * 64, chars=chars)
            (tmp_path / f"{i}.safetensors").write_bytes(blob)
            rows.append([guard.sha(blob), "a" * 64, list(chars)])

    def freeze():
        data = guard.encoded(dict(version=guard.FORMAT, heads=rows))
        (tmp_path / "manifest.json").write_bytes(data)
        return tmp_path, guard.sha(data)

    return rows, freeze


def test_two_different_models_on_same_vocabulary(guard, pair, room):
    rows, freeze = pair
    folder, pin = freeze()
    a, b = guard._load(folder, pin)
    assert a.lookup == b.lookup and not a.training and not b.training
    original = SimpleNamespace(alerts=lambda *args: ((0, 1),))
    review = guard.Review(original, (a, b))
    assert isinstance(review.alerts(room, "执行回家", ("房间",)), tuple)
    b.train()
    for text in ("回家回家", "开玄关灯", "执行回家，再开玄关灯", "晚安"):
        assert review.alerts(room, text, ("房间",)) == ((0, 1),)
    with pytest.raises(ValueError, match="incompatible_scene_heads"):
        review.alerts(room, "执行回家", ("房间",))
    with pytest.raises(ValueError, match="wrong_scene_manifest"):
        guard._load(folder, "0" * 64)
    body = json.loads((folder / "manifest.json").read_bytes())["heads"]
    old = guard.encoded(body)
    (folder / "manifest.json").write_bytes(old)
    with pytest.raises(ValueError, match="invalid_scene_scope_manifest"):
        guard._load(folder, guard.sha(old))
    rows[1][0] = rows[0][0]
    with pytest.raises(ValueError, match="incompatible_scene_heads"):
        guard._load(*freeze())
    rows[1] = body[1]
    rows[1][1] = "b" * 64
    with pytest.raises(ValueError, match="incompatible_scene_heads"):
        guard._load(*freeze())
    rows[1][1] = "a" * 64
    (folder / "0.safetensors").write_bytes(b"broken")
    with pytest.raises(ValueError, match="checkpoint_mismatch"):
        guard._load(*freeze())


def test_release_pins(guard):
    a, b, c = ("1" * 64, "2" * 64, "3" * 64)
    assert len({guard.digest(a, b), guard.digest(b, a), guard.digest(a, c), guard.scenes.digest(a)}) == 4
    with pytest.raises(ValueError, match="wrong_scene_review_package"):
        guard.start(SimpleNamespace(digest=a), guard.digest(a, c), None, b)
    with pytest.raises(ValueError, match="invalid_scene_review_pin"):
        guard.digest("wrong", b)


def test_plain_requires_whole_utterance_both_models_and_coverage(guard, room):
    row = guard.spans.encode(room, "执行回家")
    lookup = guard.spans.table(("执", "行"))
    previous = ((0, 1),)
    clean = torch.tensor([[[1.0, 0.0, 0.0]] * 3] * 2)
    assert guard._combine(row, previous, lookup, clean) == ()
    assert guard._combine(row, previous, {}, clean) == previous
    assert guard._combine(row, (), lookup, clean) == ()
    # A single uncertain position outside the original span preserves the veto.
    for index in (0, 1):
        whole = clean.clone()
        whole[index, 2] = torch.tensor([0.5, 0.5, 0.0])
        assert guard._combine(row, (), lookup, whole) == ()
        whole[1 - index, 2] = torch.tensor([0.4, 0.6, 0.0])
        assert guard._combine(row, (), lookup, whole) == ((0, 4),)
        assert guard._combine(row, previous, lookup, whole) == ((0, 4),)
        p = clean.clone()
        p[index, 1] = torch.tensor([0.99, 0.01, 0.0])
        assert guard._combine(row, previous, lookup, p) == previous
        p[index, 1] = torch.tensor([0.0, 0.0, 1.0])
        assert guard._combine(row, previous, lookup, p) == previous
    more = clean.clone()
    more[0, 1] = torch.tensor([0.0, 1.0, 0.0])
    assert guard._combine(row, (), lookup, more) == ()
    more[1, 1] = torch.tensor([0.0, 1.0, 0.0])
    assert guard._combine(row, (), lookup, more) == ((1, 2),)
    assert guard._combine(row, previous, lookup, more) == ((0, 2),)


@pytest.mark.parametrize("defect", ["missing", "length", "classes", "nan", "negative", "sum", "type"])
def test_reject_invalid_output(guard, room, defect):
    row = guard.spans.encode(room, "执行回家")
    data = torch.tensor([[[1.0, 0.0, 0.0]] * 3] * 2)
    if defect == "missing":
        data = data[:1]
    if defect == "length":
        data = data[:, :2]
    if defect == "classes":
        data = data[:, :, :2]
    if defect == "nan":
        data[1, 1, 2] = float("nan")
    if defect == "negative":
        data[0, 0, 1] = -0.01
    if defect == "sum":
        data[0, 1, 1] = 0.1
    if defect == "type":
        data = data.long()
    with pytest.raises(ValueError, match="invalid_scene_span_probabilities"):
        guard._combine(row, ((0, 1),), {}, data)


def test_scope_training_preserves_exact_targets_and_default(guard, room):
    import home_base_span_train as training

    s = guard.spans
    primary = s.encode(room, "回家")
    added = s.encode(room, "回家再开闸")
    context = s.encode(room, "别动闸，执行回家")
    mixed = s.encode(room, "别动闸，回家再开泵")
    rows = [
        (primary, []),
        (added, [(4, 5, s.EXTRA)]),
        (context, [(2, 3, s.CONTEXT)]),
        (mixed, [(2, 3, s.CONTEXT), (8, 9, s.EXTRA)]),
    ]
    _, plain = training.prepare(rows)
    _, scoped = training.prepare(rows, scene_scope=True)
    assert [target[at] for target, at in zip(scoped, (0, 0, -1, 4), strict=True)] == [
        s.PLAIN,
        s.EXTRA,
        s.CONTEXT,
        s.EXTRA,
    ]
    for (row, annotations), first, second in zip(rows, plain, scoped, strict=True):
        assert first == s.labels(row, annotations)
        for pos, token in enumerate(row.symbols):
            if not s._known(token):
                assert first[pos] == second[pos]
    with pytest.raises(ValueError, match="missing_scene_scope_class"):
        training.prepare(rows[1:], scene_scope=True)
    with pytest.raises(ValueError, match="invalid_scene_scope_mode"):
        training.prepare(rows, scene_scope=1)
    for invalid in ["开灯", "开玄关灯", "回家和玄关灯", "回家回家"]:
        row = s.encode(room, invalid)
        with pytest.raises(ValueError, match="single_scene_required"):
            training.prepare([*rows, (row, [])], scene_scope=True)
        with pytest.raises(ValueError, match="single_scene_required"):
            guard._combine(row, (), {}, torch.tensor([[[1.0, 0.0, 0.0]] * len(row.symbols)] * 2))
