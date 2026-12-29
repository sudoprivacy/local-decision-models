"""Synthetic CPU coverage for the offline per-mention place review."""

from pathlib import Path

import pytest

from ldm.home_base import Device, Room

ROOM = Room("内厅", (Device("门外光感", "sensor"), Device("壁灯", "lamp"), Device("壁灯1", "lamp")))


@pytest.fixture
def mod(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_place_preview as cli

    return cli


def test_references_keep_original_order_and_trailing_qualifiers(mod):
    p = mod.place
    text = "内厅的壁灯1开，门外光感报数，壁灯1别动外间的"
    a = p.encode(ROOM, text)
    b = p.encode(Room(ROOM.name, ROOM.devices[::-1]), text)
    assert a == b and len(a.positions) == 3
    assert [text[slice(*a.sequence.offsets[i])] for i in a.positions] == ["壁灯1", "门外光感", "壁灯1"]
    assert a.sequence.symbols[-3:] == tuple("外间的")
    assert a.sequence.symbols[:2] == (p._ROOM, p._ROOM)
    assert "光" not in a.sequence.symbols
    assert p.encode(ROOM, "打开壁灯10").sequence.symbols[-2:] == (p.spans.DIGIT,) * 2


def test_end_marker_is_per_request_and_does_not_truncate_a_full_length_utterance(mod):
    p = mod.place
    rows = [p.encode(ROOM, q) for q in ("灯" * 300, "壁灯", "这里有什么")]
    x, lengths = p._batch(rows, {})
    assert lengths.tolist() == [301, 2, 6]
    assert x[1, :3].tolist() == [p._DEVICE, p._END, p.spans.PAD]
    assert x[0, 300] == p._END and x[2, 5] == p._END
    assert p.labels(rows[2], (), 0) == (p._IGNORE,) * 5 + (0,)


@pytest.mark.parametrize("mentions,whole", [((0,), 0), ((0, True), 1), ((1, 0), 0), ((0, 0), 2), ((3, 1), 1)])
def test_bad_labels_do_not_train(mod, mentions, whole):
    p = mod.place
    with pytest.raises(ValueError, match="supervision"):
        p.labels(p.encode(ROOM, "开壁灯，关壁灯1"), mentions, whole)


def test_ignored_foreign_name_needs_a_separate_local_reference(mod):
    p = mod.place
    phrase = "邻居的壁灯不动，打开壁灯1"
    assert p.in_scope(ROOM, phrase, (2, 0, 0), ["壁灯1"])
    assert not p.in_scope(ROOM, phrase, (2, 0, 0), ["壁灯"])
    assert p.in_scope(ROOM, "隔间的壁灯不用动，开本屋壁灯", (2, 0, 0), ["壁灯"])
    assert not p.in_scope(ROOM, phrase, (1, 0, 0), ["壁灯1"])
    assert not p.in_scope(ROOM, phrase, (0, 0, 1), ["壁灯1"])
    with pytest.raises(ValueError, match="wrong_location_count"):
        p.in_scope(ROOM, phrase, (0, 0), ["壁灯"])


def test_majority_is_per_mention_and_three_different_votes_withhold(mod):
    p = mod.place
    assert p.majority(((2, 0, 0), (2, 1, 0), (1, 0, 1))) == (2, 0, 0)
    assert p.majority(((2, 0), (1, 0), (0, 0))) == (1, 0)
    assert not p.local((0, 2))
    assert p._vote(mod.torch.tensor([[0.5, 0.5, 0.0], [1.0, -0.1, 0.0]])) == (1, 0)
    with pytest.raises(ValueError, match="scores"):
        p._vote(mod.torch.tensor([[float("nan"), 0, 0]]))
    with pytest.raises(ValueError):
        p.majority(((0,), (0, 0), (0, 0)))
    with pytest.raises(ValueError):
        p.majority(((1,), (1,)))
    with pytest.raises(ValueError):
        p.local((False,))


def test_private_package_requires_real_design_and_full_runtime_binding(mod, tmp_path):
    from safetensors.torch import save

    p = mod.place
    chars = ("厅", "窗")
    net = p.spans.Tagger(chars).eval()
    meta = dict(version=p.VERSION, design="b" * 64, vocab=mod.sha(mod.encoded(chars)))
    payload = save(net.state_dict(), metadata=meta)
    weights = tmp_path / "head.safetensors"
    weights.write_bytes(payload)
    d = tmp_path / "trial"
    args = dict(
        digest=mod.sha(payload),
        design=meta["design"],
        chars=chars,
        kit_digest="c" * 64,
        referee_digest="d" * 64,
    )
    digest = mod.package(d, weights, **args)
    bundle = mod.load_panel([d], [digest], "c" * 64, "d" * 64)
    row = p.encode(ROOM, "开壁灯")
    assert mod.ballot(bundle, row) == p.predict(net, [row])[0]
    with pytest.raises(FileExistsError):
        mod.package(d, weights, **args)
    for kit, ref in [("f", "d"), ("c", "e")]:
        with pytest.raises(ValueError, match="incompatible"):
            mod.load_head(d, digest, kit * 64, ref * 64)
    with pytest.raises(ValueError, match="duplicate"):
        mod.load_panel([d] * 3, [digest] * 3, "c" * 64, "d" * 64)
    with pytest.raises(ValueError, match="one_or_three"):
        mod.load_panel([d] * 2, [digest] * 2, "c" * 64, "d" * 64)
    with pytest.raises(ValueError, match="place_metadata_mismatch"):
        p.restore(weights, digest=args["digest"], design="a" * 64, chars=chars)
    (d / "place.safetensors").write_bytes(payload + b"!")
    with pytest.raises(ValueError, match="place_digest_mismatch"):
        mod.load_head(d, digest, "c" * 64, "d" * 64)
    (d / "place.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="manifest_mismatch"):
        mod.load_head(d, digest, "c" * 64, "d" * 64)


def test_invalid_training_bounds_and_incomplete_classes(mod, monkeypatch):
    p = mod.place
    settings = dict(seed=1, steps=1, seconds=1, size=1)
    row = p.encode(ROOM, "打开壁灯")
    monkeypatch.setattr(p.torch, "get_num_threads", lambda: 2)
    with pytest.raises(ValueError, match="single_cpu"):
        p.fit([(row, (0,), 0)], **settings)
    monkeypatch.setattr(p.torch, "get_num_threads", lambda: 1)
    with pytest.raises(ValueError, match="incomplete"):
        p.fit([(row, (0,), 0)], **settings)
    with pytest.raises(ValueError, match="limits"):
        p.fit([(row, (0,), 0)], **(settings | {"steps": 1201}))
