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
        return lambda *_: (_plan("mentor"), 1, 0)

    monkeypatch.setattr(kit.fit, "wrap", check)
    worker = factory("score", "head")
    source = _catalog()
    assert worker(source, dict(source, text="明天把走廊灯点上")) == (_plan("mentor"), 1, 0)
    assert worker(source, dict(source, text="明天把客厅走廊灯点上"))[0]["abstained"] == "room_conflict"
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


def _plan(route):
    return dict(
        schema="home.turn.experiment.v1",
        mode="advice",
        executed=False,
        inference_ms=32,
        route=route,
        request_binding="a" * 64,
        steps=[],
        preserve=[],
    )


def _catalog():
    return dict(
        room="库房",
        registered_rooms=["库房", "客厅", "Room 5"],
        snapshot={"devices": [dict(label="走廊灯", product_type=3, state={})]},
    )


@pytest.mark.parametrize("other", ["客厅", "ＲＯＯＭ ５", "room 5"])
def test_room_handoff_requires_local_scope(kit, other):
    source = _catalog()
    proposal = _plan("mentor")
    calls = []

    def propose(doc, record):
        calls.append((doc, record))
        return proposal, 1, 0

    request = kit._local_handoffs(propose, "b" * 64)
    record = dict(source, text=f"到点后把{other}的走廊灯打开，库房别动")
    plan, batches, scopes = request(source, record)
    assert calls == [(source, record)] and (batches, scopes) == (1, 0)
    assert proposal == _plan("mentor")
    assert plan["route"] == "stop" and plan["abstained"] == "room_conflict"
    assert plan["request_binding"] != proposal["request_binding"]
    assert plan["executed"] is False and not plan["steps"] and not plan["preserve"]
    second = request(source, dict(record, text=record["text"] + "。"))[0]
    assert second["request_binding"] != plan["request_binding"]


@pytest.mark.parametrize("route", ["mentor", "stop", "inventory"])
def test_existing_plans_remain_intact(kit, route):
    plan = _plan(route)
    source = _catalog()
    record = dict(source, text="明天早上打开库房的走廊灯")
    answer = (plan, 1, 0)
    request = kit._local_handoffs(lambda *_: answer, "c" * 64)
    assert request(source, record) == answer


def test_invalid_or_missing_room_never_confirms_an_external_plan(kit):
    source = _catalog()
    record = dict(source, text="明天早上打开走廊灯")
    request = kit._local_handoffs(lambda *_: (_plan("mentor"), 1, 0), "c" * 64)
    with pytest.raises(ValueError, match="ambiguous_or_missing_site_room"):
        request(dict(source, registered_rooms=["客厅"]), record)
