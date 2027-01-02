"""Verify both heads, the parent release and the local-only serving contract."""

import json
import sys
from pathlib import Path

import pytest
import torch


@pytest.fixture
def kit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_handoff_release as kit

    return kit


@pytest.fixture
def fixture(kit, tmp_path, monkeypatch):
    model, release, mixed, heads, out = [tmp_path / p for p in ("nf4", "base", "mixed", "heads", "out")]
    heads.mkdir()
    parent, training = "b" * 64, "c" * 64
    pins = {}
    receipt = object()

    def prepare(m, r, d, pin):
        if (m, r, d, pin) != (model, release, mixed, parent):
            raise ValueError("wrong_parent")
        return receipt, "builder"

    monkeypatch.setattr(kit.mixed, "prepare", prepare)

    def save(name, width, identity=parent):
        model = kit.fit.ridge.Readout(
            torch.zeros(width, dtype=torch.float64),
            torch.ones(width, dtype=torch.float64),
            0.0,
            kit.fit.contract(identity, training, name),
        )
        raw = kit.fit.pack.serialize(model)
        (heads / kit._filename(name)).write_bytes(raw)
        pins[name] = kit.sha(raw)

    for arm in kit.fit.ARMS:
        save(arm, 4096)

    def publish():
        return kit.seal(
            model, release, mixed, parent, checkpoints=heads, training=training, pins=pins, output=out
        )

    return (model, release, mixed, out), publish, save, receipt


def test_load_same_sealed_pair(kit, fixture, monkeypatch):
    args, publish, _, receipt = fixture
    pin = publish()
    saved, factory = kit.prepare(*args, pin)
    assert saved is receipt
    assert sorted(p.name for p in args[-1].iterdir()) == [
        "handoff.json",
        "intent.private.safetensors",
        "review.private.safetensors",
    ]

    def check(build, score, head, read, *, release):
        assert (build, score, head, release) == ("builder", "score", "head", pin)
        votes = read(torch.ones((1, 2, 4096)))
        assert len(votes) == 2 and min(votes) > 0
        return "ready"

    monkeypatch.setattr(kit.fit, "wrap", check)
    assert factory("score", "head") == "ready"
    with pytest.raises(ValueError, match="new_private_output"):
        publish()
    with pytest.raises(ValueError, match="wrong_parent"):
        kit.prepare(args[0], args[1], args[2] / "other", args[3], pin)


@pytest.mark.parametrize("change", ["width", "parent"])
def test_cannot_publish_incompatible_heads(kit, fixture, change):
    args, publish, save, _ = fixture
    if change == "width":
        save("review", 4095)
    else:
        save("review", 4096, "a" * 64)
    with pytest.raises(ValueError, match="width|contract"):
        publish()
    assert not args[-1].exists()


@pytest.mark.parametrize(
    "change", ["extra", "absent", "mutated", "version", "runtime", "digest", "mode", "swap"]
)
def test_reject_bad_release(kit, fixture, change, monkeypatch):
    args, publish, _, _ = fixture
    pin = publish()
    folder = args[-1]
    marker = folder / "handoff.json"
    review = folder / kit._filename("review")
    if change == "extra":
        (folder / "extra").touch()
    elif change == "absent":
        review.unlink()
    elif change == "mutated":
        review.write_bytes(b"broken")
    elif change == "digest":
        pin = "a" * 64
    elif change == "runtime":
        monkeypatch.setattr(kit, "_sources", lambda: {})
    else:
        fields = json.loads(marker.read_bytes())
        if change == "swap":
            fields["weights"]["review"], fields["weights"]["intent"] = (
                fields["weights"]["intent"],
                fields["weights"]["review"],
            )
        else:
            fields[change] = "other"
        marker.write_bytes(kit.encoded(fields))
        pin = kit.sha(marker.read_bytes())
    with pytest.raises(ValueError):
        kit.prepare(*args, pin)


def test_serving_limits_and_verification_without_model(kit, fixture, monkeypatch, capsys):
    args, publish, _, _ = fixture
    pin = publish()
    options = ["--digest", pin]
    for flag, path in zip(("model", "release", "mixed", "handoff"), args, strict=True):
        options.extend(["--" + flag, str(path)])
    monkeypatch.setattr(kit.os, "umask", lambda value: None)
    monkeypatch.setattr(kit.torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(kit, "load", lambda *_: pytest.fail("unexpected model load"))
    monkeypatch.setattr(sys, "argv", ["kit", "verify", *options])
    kit.main()
    assert json.loads(capsys.readouterr().out) == {"digest": pin, "verified": True, "version": kit.VERSION}
    for seconds, count in [(0, 1), (86401, 1), (1, 0), (1, 10001)]:
        flags = ["--seconds", str(seconds), "--requests", str(count), "--catalog-sha256", "a" * 64]
        monkeypatch.setattr(
            sys, "argv", ["kit", "serve", *options, *flags, "--catalog", "c", "--directory", "s"]
        )
        with pytest.raises(SystemExit) as exc:
            kit.main()
        assert exc.value.code == 2
