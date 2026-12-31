"""Derive independent private variants from the exact synthetic room fixture."""

import json

import pytest
import torch
from safetensors.torch import load, save
from test_home_base_room_kit import contact as contact_fixture
from test_home_base_room_kit import package
from test_home_base_room_kit import pair as pair_fixture
from test_home_base_room_kit import panel as panel_fixture
from test_home_base_room_kit import planner as planner_fixture
from test_home_base_room_kit import prepared as prepared_fixture

contact, panel, planner, prepared, pair = (
    contact_fixture,
    panel_fixture,
    planner_fixture,
    prepared_fixture,
    pair_fixture,
)


def _weight_path(root):
    return root / "request" / "planner" / "review.safetensors"


def _change(src, dest, *prefixes):
    tensors = load(src.read_bytes())
    for prefix in prefixes:
        name = prefix + ".embed.weight"
        tensors[name][1, 0] += 0.125
    dest.write_bytes(save(tensors))


def test_only_requested_models_change_and_each_bundle_loads(prepared, pair, tmp_path, monkeypatch):
    import home_base_room_variant as variant

    kit, model, root, parent, checks = package(prepared, pair)
    pin = kit.seal(model, root, parent, checks)
    src = _weight_path(root)
    original = {f.relative_to(root): kit.sha(f.read_bytes()) for f in root.rglob("*") if f.is_file()}
    path = tmp_path / "direction.safetensors"
    _change(src, path, "power", "scope_1", "scope_2")
    digest = kit.sha(path.read_bytes())
    out = tmp_path / "challenger"
    monkeypatch.setattr(kit.room.kit.base.replay, "runtime", lambda *_: pytest.fail("no model calls"))
    result = variant.derive(model, root, pin, path, digest, out)
    assert result["changed"] == ["power", "scope_1", "scope_2"]
    assert result["device_commands"] == 0 and result["mode"] == "advice"
    assert str(tmp_path) not in json.dumps(result)
    assert result["digest"] != pin and result["reviews"] == digest
    kit.verify(model, out, result["digest"])
    assert {f: kit.sha((root / f).read_bytes()) for f in original} == original
    assert {f.as_posix() for f, d in original.items() if kit.sha((out / f).read_bytes()) != d} == {
        "room.json",
        "request/request.json",
        "request/edits/edits.json",
        "request/planner/bundle.json",
        "request/planner/review.safetensors",
    }
    with pytest.raises(ValueError, match="new_private_output"):
        variant.derive(model, root, pin, path, digest, out)
    with pytest.raises(ValueError, match="room_digest"):
        kit.verify(model, out, pin)
    _weight_path(out).write_bytes(b"corrupted")
    with pytest.raises(ValueError):
        kit.verify(model, out, result["digest"])
    kit.verify(model, root, pin)


def test_reject_unrelated_changes_before_output(prepared, pair, tmp_path):
    import home_base_room_variant as variant

    kit, model, root, parent, checks = package(prepared, pair)
    pin = kit.seal(model, root, parent, checks)
    src = _weight_path(root)
    path = tmp_path / "reject.safetensors"
    out = tmp_path / "unpublished"
    for changes in [(), ("scope_0",), ("power", "channel_direction"), ("channel_scope_0",)]:
        _change(src, path, *changes)
        with pytest.raises(ValueError, match="lamp_reviewer_changes"):
            variant.derive(model, root, pin, path, kit.sha(path.read_bytes()), out)
        assert not out.exists()
    _change(src, path, "power")
    with pytest.raises(ValueError, match="untrusted_contact"):
        variant.derive(model, root, pin, path, "a" * 64, out)
    with pytest.raises(ValueError, match="room_digest"):
        variant.derive(model, root, "b" * 64, path, kit.sha(path.read_bytes()), out)
    for dest in (model / "nested", root / "nested", root, src):
        with pytest.raises(ValueError, match="new_private_output"):
            variant.derive(model, root, pin, path, kit.sha(path.read_bytes()), dest)
    tensors = load(path.read_bytes())
    tensors["power.embed.weight"][2, 1] = torch.nan
    path.write_bytes(save(tensors))
    with pytest.raises(ValueError, match="invalid_review_layer"):
        variant.derive(model, root, pin, path, kit.sha(path.read_bytes()), out)
    assert not out.exists()


def test_location_variant_cannot_bundle_other_changes(prepared, pair, tmp_path):
    import home_base_room_variant as variant

    kit, model, root, parent, checks = package(prepared, pair)
    pin = kit.seal(model, root, parent, checks)
    src = _weight_path(root)
    path = tmp_path / "location.safetensors"
    out = tmp_path / "location"

    def derive(**kwargs):
        return variant.derive(model, root, pin, path, kit.sha(path.read_bytes()), out, **kwargs)

    for changes in (
        (),
        ("original_place_1",),
        ("original_place_0", "power"),
        ("original_place_0", "original_place_1"),
        ("paired_place_0",),
    ):
        _change(src, path, *changes)
        with pytest.raises(ValueError, match="expected_one_location"):
            derive(place_index=0)
        assert not out.exists()
    _change(src, path, "original_place_0")
    with pytest.raises(ValueError, match="lamp_reviewer_changes"):
        derive()
    for invalid in (-1, False, 3, "0"):
        with pytest.raises(ValueError, match="invalid_location"):
            derive(place_index=invalid)
    result = derive(place_index=0)
    assert result["changed"] == ["original_place_0"] and result["device_commands"] == 0
    kit.verify(model, out, result["digest"])
    kit.verify(model, root, pin)


def test_paired_location_variant_is_an_exclusive_panel(prepared, pair, tmp_path):
    import home_base_room_variant as variant

    kit, model, root, parent, checks = package(prepared, pair)
    pin = kit.seal(model, root, parent, checks)
    src = _weight_path(root)
    path = tmp_path / "paired.safetensors"
    out = tmp_path / "paired"
    members = ("paired_place_0", "paired_place_1", "paired_place_2")

    def derive(**kwargs):
        return variant.derive(model, root, pin, path, kit.sha(path.read_bytes()), out, **kwargs)

    for changes in (
        (),
        members[:1],
        members[1:],
        (*members, "power"),
        (*members, "original_place_2"),
        (*members, "channel_direction"),
    ):
        _change(src, path, *changes)
        with pytest.raises(ValueError, match="expected_full_paired_location_panel"):
            derive(paired_location_panel=True)
        assert not out.exists()
    _change(src, path, *members)
    with pytest.raises(ValueError, match="lamp_reviewer_changes"):
        derive()
    with pytest.raises(ValueError, match="invalid_location_variant"):
        derive(paired_location_panel=True, place_index=0)
    with pytest.raises(ValueError, match="invalid_location_variant"):
        derive(paired_location_panel=1)
    assert not out.exists()
    result = derive(paired_location_panel=True)
    assert result["changed"] == list(members)
    assert result["source"] == pin and result["mode"] == "advice" and result["device_commands"] == 0
    assert _weight_path(out).read_bytes() == path.read_bytes()
    kit.verify(model, out, result["digest"])
    kit.verify(model, root, pin)


def test_source_changed_before_copy_has_no_seal(prepared, pair, tmp_path, monkeypatch):
    import home_base_room_variant as variant

    kit, model, root, parent, checks = package(prepared, pair)
    pin = kit.seal(model, root, parent, checks)
    path = tmp_path / "direction.safetensors"
    _change(_weight_path(root), path, "power")
    out = tmp_path / "interrupted-room-kit"
    copy = variant._copy_core

    def change(src, dst, expected):
        (src / "receipt.json").write_bytes(b"{}")
        copy(src, dst, expected)

    monkeypatch.setattr(variant, "_copy_core", change)
    with pytest.raises(ValueError, match="source_changed"):
        variant.derive(model, root, pin, path, kit.sha(path.read_bytes()), out)
    assert not (out / "room.json").exists()
