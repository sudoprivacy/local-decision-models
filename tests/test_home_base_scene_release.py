"""The opt-in scene worker verifies its frozen parent before opening a local trial."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def release(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_scene_release as cli

    parent = SimpleNamespace(digest="a" * 64)
    args = SimpleNamespace(
        mode="serve",
        model=tmp_path,
        release=tmp_path,
        directory=tmp_path,
        catalog=tmp_path / "room.json",
        catalog_sha256="b" * 64,
        seconds=60,
        requests=5,
        digest=cli.selection.digest(parent.digest),
        parent_digest=parent.digest,
    )
    for key in (*cli.KEYS, "lamp_update", "scene_review"):
        setattr(args, key, tmp_path / key if key in cli.KEYS else None)
        setattr(args, key + "_pin", "e" * 64 if key in cli.KEYS else None)
    monkeypatch.setattr(cli.registered, "prepare", Mock(return_value=parent))
    monkeypatch.setattr(cli.registered, "serve", Mock())
    monkeypatch.setattr(cli.registered.service, "catalog", Mock(return_value={"registered_scenes": ["就寝"]}))
    return cli, parent, args


def test_scene_cli_verify_never_launches_a_worker(release, monkeypatch):
    cli, parent, args = release
    args.mode = "verify"
    args.digest = None
    monkeypatch.setattr(cli.selection, "start", Mock(side_effect=AssertionError))
    result = cli.run(args)
    assert result == dict(
        verified=True,
        version=cli.selection.VERSION,
        mode="advice",
        digest=cli.selection.digest(parent.digest),
    )
    cli.selection.start.assert_not_called()
    cli.registered.service.catalog.assert_not_called()
    cli.registered.serve.assert_not_called()


def test_worker_keeps_original_and_reviewed_branches_separate(release, monkeypatch):
    cli, parent, args = release
    monkeypatch.setattr(cli.review, "_load", Mock(return_value=()))
    monkeypatch.setattr(cli.selection, "start", Mock(return_value=(1, 2)))
    monkeypatch.setattr(cli.review, "start", Mock(return_value=(3, 4)))
    old = cli.prepare(parent, args.parent_digest)
    assert old.start(old.digest) == 1
    args.scene_review = args.directory / "review"
    args.scene_review_pin = "d" * 64
    with pytest.raises(ValueError, match="wrong_scene_digest"):
        cli.run(args)
    cli.registered.serve.assert_not_called()
    args.digest = cli.review.digest(parent.digest, args.scene_review_pin)
    assert cli.run(args) is None
    trial = cli.registered.serve.call_args.args[0]
    cli.registered.serve.assert_called_once_with(
        trial, args.digest, args.directory, args.catalog, args.catalog_sha256, seconds=60, requests=5
    )
    cli.registered.service.catalog.assert_called_once_with(args.catalog, args.catalog_sha256)
    with pytest.raises(ValueError, match="wrong_scene_digest"):
        trial.start(old.digest)
    assert trial.start(args.digest) == 3
    cli.review.start.assert_called_once_with(parent, args.digest, args.scene_review, args.scene_review_pin)
    cli.selection.start.assert_called_once_with(parent, old.digest)


@pytest.mark.parametrize(
    ("name", "value", "reason"),
    [
        ("scene_review_pin", "d" * 64, "incomplete_scene_review"),
        ("scene_review", Path("missing"), "incomplete_scene_review"),
        ("parent_digest", "c" * 64, "wrong_parent_digest"),
        ("digest", "c" * 64, "wrong_scene_digest"),
        ("digest", None, "missing_scene_configuration"),
        ("directory", None, "missing_scene_configuration"),
        ("catalog", None, "missing_scene_configuration"),
        ("mode", "execute", "missing_scene_configuration"),
    ],
)
def test_reject_incomplete_or_swapped_release(release, name, value, reason):
    cli, _, args = release
    setattr(args, name, value)
    with pytest.raises(ValueError, match=reason):
        cli.run(args)
    cli.registered.serve.assert_not_called()


@pytest.mark.parametrize("count", [0, 20])
def test_scene_count_verified_before_serving(release, count):
    cli, _, args = release
    cli.registered.service.catalog.return_value = {"registered_scenes": [str(i) for i in range(count)]}
    with pytest.raises(ValueError, match="invalid_scene_count"):
        cli.run(args)
    cli.registered.serve.assert_not_called()
