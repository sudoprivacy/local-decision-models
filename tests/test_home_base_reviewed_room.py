"""The portable room review manifest binds fixed local artifacts, never remote paths."""

from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def release(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_reviewed_room as m

    def digest(s):
        return m.sha(s.encode())

    parts = {p: digest(p) for p in m.PARTS}
    purposes = [
        dict(digest=digest(str(i)), design=digest("train" + str(i)), chars=["中", "文"]) for i in range(3)
    ]
    return m, tmp_path, digest("prior"), parts, purposes


def test_manifest_deterministic_and_versioned(release):
    m, d, prior, parts, ps = release
    raw = m.manifest(prior, parts, ps)
    assert raw == m.manifest(prior, dict(reversed(list(parts.items()))), ps)
    (d / "reviews.json").write_bytes(raw)
    spec = m._read_manifest(d, m.sha(raw))
    assert spec["parts"] == parts and spec["purposes"] == ps
    assert m.manifest(prior, parts, ps[::-1]) != raw
    assert m.manifest("3" * 64, parts, ps) != raw
    for key in parts:
        assert m.manifest(prior, dict(parts, **{key: "a" * 64}), ps) != raw
    with pytest.raises(ValueError):
        m._read_manifest(d, "d" * 64)


@pytest.mark.parametrize(
    "defect", ["extra", "missing", "invalid", "copied", "design", "repeat", "key", "characters"]
)
def test_swapped_or_unbound_artifacts(release, defect):
    m, d, prior, parts, ps = release
    if defect == "extra":
        parts["../outside"] = "b" * 64
    if defect == "missing":
        parts.pop("dual1")
    if defect == "invalid":
        parts["flat"] = "file"
    if defect == "copied":
        parts["flat"] = parts["effects"]
    if defect == "design":
        ps[0]["design"] = "not-a-digest"
    if defect == "repeat":
        ps[2] = deepcopy(ps[0])
    if defect == "key":
        ps[0]["path"] = "outside"
    if defect == "characters":
        ps[0]["chars"] = ["乙", "甲", "甲"]
    with pytest.raises(ValueError):
        m.manifest(prior, parts, ps)


@pytest.mark.parametrize("defect", ["source", "schema", "duplicate", "format"])
def test_reject_even_rehashed_corrupt_descriptors(release, defect):
    m, d, prior, parts, ps = release
    raw = m.manifest(prior, parts, ps)
    if defect == "source":
        raw = raw.replace(b"both_scope", b"shadow_scope")
    if defect == "schema":
        raw = raw.replace(b"v1", b"v2", 1)
    if defect == "duplicate":
        raw = b'{"version":"x",' + raw[1:]
    if defect == "format":
        raw += b"\n"
    (d / "reviews.json").write_bytes(raw)
    with pytest.raises(ValueError):
        m._read_manifest(d, m.sha(raw))


def test_verify_and_load_order(release, monkeypatch):
    m, d, prior, parts, ps = release
    calls = []

    def prepare(*args):
        calls.append("before")
        raise ValueError("incomplete_release")

    def fail(*a):
        pytest.fail("model loaded without verification")

    monkeypatch.setattr(m, "prepare", prepare)
    monkeypatch.setattr(m.named.update.contact.base.replay, "runtime", fail)
    with pytest.raises(ValueError, match="incomplete_release"):
        m.load(d, d, d, prior)
    assert calls == ["before"]


def test_one_scorer_for_groups_and_named_turns(release, monkeypatch):
    m, d, prior, parts, ps = release
    pin = m.sha(m.manifest(prior, parts, ps))
    (d / "reviews.json").write_bytes(m.manifest(prior, parts, ps))
    trainer = object()
    opts = object()
    head = object()
    monkeypatch.setattr(m.named, "_restore", lambda *a: (prior, head))
    monkeypatch.setattr(m.named.update, "_prepare", lambda *a: (prior, trainer, opts, opts, opts, opts, opts))

    def single(base, spec, got, prepared):
        assert base == d and spec["recipe"] == prior and got is head and prepared[1] is trainer
        return "revision", lambda score: score

    monkeypatch.setattr(m, "_individual", single)
    monkeypatch.setattr(m.named.update.kit, "_reviewer", lambda parent, call, *args: call)

    def build(group, score, *, room_options, individual_factory):
        assert room_options and group(score) is score and individual_factory(score) is score
        return "ready"

    monkeypatch.setattr(m.named.update.groups, "build", build)
    labels, run = m.prepare(d, d, d, pin)
    assert labels is trainer and run(object()) == "ready"
