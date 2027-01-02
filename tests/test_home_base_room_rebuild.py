"""Rebuild and bind an advice-only release using synthetic private fixtures."""

import json
import sys

import pytest
from test_home_base_named_room import make
from test_home_base_room_update import contact as contact_fixture
from test_home_base_room_update import example as example_fixture
from test_home_base_room_update import pair as pair_fixture
from test_home_base_room_update import panel as panel_fixture
from test_home_base_room_update import planner as planner_fixture
from test_home_base_room_update import prepared as prepared_fixture

contact, panel, planner, prepared, pair, example = (
    contact_fixture,
    panel_fixture,
    planner_fixture,
    prepared_fixture,
    pair_fixture,
    example_fixture,
)


def _reviews(kit, tmp_path, update):
    folder = tmp_path / "archived"
    folder.mkdir()
    (folder / "update.safetensors").write_bytes(update)
    recipe, _, weights = make(kit.named, folder, kit.sha(update))
    weights.rename(folder / "address.safetensors")

    def member(key):
        data = key.encode()
        (folder / f"{key}.safetensors").write_bytes(data)
        return kit.sha(data)

    purposes = [dict(digest=member(f"purpose{i}"), design=str(i) * 64, chars=["一", "闭"]) for i in range(3)]
    raw = kit.manifest(recipe, {k: member(k) for k in kit.PARTS}, purposes)
    (folder / "reviews.json").write_bytes(raw)
    return folder, kit.sha(raw)


def test_rebuild_with_fixed_weights(example, planner, tmp_path, monkeypatch):  # noqa: F811
    import home_base_room_rebuild as kit

    u, model, root, pin, original, parts = example
    _, (_, _, receipt, manifest, *_) = planner
    raw = u.pack(pin, original, parts)
    reviews, key = _reviews(kit.reviewed, tmp_path, raw)
    # Exercise the real parent and update builders. Only the last reviewer
    # ensemble has placeholder artifacts in this fixture.
    monkeypatch.setattr(kit.reviewed, "_individual", lambda *_: (None, None))
    monkeypatch.setattr(u.contact.base.replay, "runtime", lambda *_: pytest.fail("9B loaded"))
    transfer = tmp_path / "transfer.json"
    digest = kit.export(model, root, reviews, room_pin=pin, review_pin=key, output=transfer)
    assert digest == u.sha(transfer.read_bytes())
    assert set(json.loads(transfer.read_bytes())["parts"]) == set(parts)
    target = tmp_path / "built"

    def build(output, **changes):
        inputs = dict(receipt=receipt, manifest=manifest, transfer=transfer, pin=digest)
        return kit.build(model, root, reviews, output=output, **(inputs | changes))

    report = build(target)
    assert report["digest"] == u.sha((target / "release.json").read_bytes())
    assert report["device_commands"] == 0 and report["mode"] == "advice"
    assert u.kit.verify(model, target / "room", report["room"])["check_count"]
    assert (target / "reviews" / "update.safetensors").read_bytes() == raw
    assert u._original(target / "room", report["room"]) == original
    with pytest.raises(ValueError, match="new_private_output_required"):
        build(target)
    with pytest.raises(ValueError, match="new_private_output_required"):
        build(root / "nested")
    with pytest.raises(ValueError, match="source_changed"):
        build(tmp_path / "foreign", pin="0" * 64)
    altered = tmp_path / "altered"
    altered.write_bytes(manifest.read_bytes() + b" ")
    with pytest.raises(ValueError, match="different_training_source"):
        build(tmp_path / "failed", manifest=altered)
    assert not (tmp_path / "failed" / "release.json").exists()
    (reviews / "purpose2.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="source_changed"):
        build(tmp_path / "bad")
    assert not (tmp_path / "bad" / "release.json").exists()
    assert (reviews / "update.safetensors").read_bytes() == raw


def test_different_parent_changes_only_binding(example):
    import home_base_room_rebuild as kit

    u, _, _, pin, original, parts = example
    raw = u.pack(pin, original, parts)
    other = u.pack("0" * 64, original, kit._variants(original, raw))
    assert raw != other
    kit._same_weights(raw, other)
    with pytest.raises(ValueError, match="changed_review_weights"):
        kit._same_weights(raw, original)


def test_mixed_release_requires_all_five_files(pair, tmp_path, monkeypatch, capsys):  # noqa: F811
    import home_base_mixed_release as kit

    root = tmp_path / "base"
    room = root / "room"
    room.mkdir(parents=True)
    (room / "room.json").write_bytes(b"{}")
    info = dict(
        version=kit.base.VERSION,
        mode="advice",
        room=kit.sha(b"{}"),
        reviews="d" * 64,
        source="e" * 64,
        device_commands=0,
    )
    marker = root / "release.json"
    marker.write_bytes(kit.encoded(info))
    parent = kit.sha(marker.read_bytes())
    model = tmp_path / "model"
    out = tmp_path / "extra"

    def weight(k):
        path = tmp_path / k
        path.write_bytes(k.encode())
        return path, kit.sha(path.read_bytes())

    a, b, c = map(weight, ["left", "right", "window"])
    checks = tuple(pair[1](i, "other") for i in (7, 8))

    def prepare(m, r, d, p, weights, *, window):
        assert (m, r, d, p) == (model, room, root / "reviews", info["reviews"])
        assert [w[0] for w in (*weights, window)] == [b"left", b"right", b"window"]
        return {}, None, "a" * 64

    monkeypatch.setattr(kit.scope, "prepare", prepare)
    digest = kit.seal(model, root, parent, scopes=(a, b), window=c, checks=checks, output=out)
    argv = [
        "kit",
        "verify",
        "--model",
        str(model),
        "--release",
        str(root),
        "--mixed",
        str(out),
        "--digest",
        digest,
    ]
    monkeypatch.setattr(sys, "argv", argv)
    kit.main()
    assert json.loads(capsys.readouterr().out)["digest"] == digest
    monkeypatch.setattr(sys, "argv", ["kit", "serve", *argv[2:]])
    with pytest.raises(SystemExit):
        kit.main()

    def check():
        return kit.prepare(model, root, out, digest)

    for f in [*out.iterdir(), marker, room / "room.json"]:
        raw = f.read_bytes()
        f.write_bytes(raw + b"x")
        with pytest.raises(ValueError):
            check()
        f.write_bytes(raw)
    check()
    (out / "unexpected").touch()
    with pytest.raises(ValueError, match="invalid_mixed_directory"):
        check()
    (out / "unexpected").unlink()
    for key in kit._SOURCES:
        with monkeypatch.context() as patch:
            sources = kit._sources()
            sources[key] = "0" * 64
            patch.setattr(kit, "_sources", lambda: sources)
            with pytest.raises(ValueError, match="wrong_mixed_runtime"):
                check()
    with pytest.raises(ValueError, match="invalid_mixed_weights"):
        kit.seal(model, root, parent, scopes=(a, a), window=c, checks=checks, output=tmp_path / "duplicate")
    assert not (tmp_path / "duplicate" / "mixed.json").exists()
