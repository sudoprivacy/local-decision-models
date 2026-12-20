"""Office-only preparation never changes the serializer or the live database."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packaging" / "office-windows"))
import office_history_ready as history  # noqa: E402

CHANNEL = ["messages"]
BOUND = {"configurable": {"thread_id": "office", "checkpoint_ns": ""}}


def idle():
    return True


def test_unrecognized_source_and_missing_binding():
    with pytest.raises(ValueError, match="unverified"):
        history.build_checkpoint_overlay(b"class CompactSqliteSaver: pass")
    with pytest.raises(ValueError, match="thread"):
        history.IdleHistory(" ")


def test_no_hidden_reads_or_error_masking():
    h = history.IdleHistory("office")
    assert not h.prepare(idle)

    class Bad:
        def loads_typed(self, data):
            raise ValueError("stored error")

    with h.reading(BOUND, CHANNEL), pytest.raises(ValueError, match="stored error"):
        h.decode(Bad(), ("json", b"abc"))
    assert not h.prepare(idle)


@pytest.fixture
def sample():
    jp = pytest.importorskip("langgraph.checkpoint.serde.jsonplus")
    from langchain_core.messages import AIMessage, HumanMessage

    base = jp.JsonPlusSerializer()
    messages = [HumanMessage(content="x" * history.MIN_BYTES), AIMessage(content="no")]
    checkpoint = {"channel_values": {"messages": jp._DeltaSnapshot(messages)}}
    return base, base.dumps_typed(checkpoint)


def fetch(h, base, data, config=BOUND, channels=CHANNEL):
    with h.reading(config, channels):
        return h.decode(base, data)


def test_once_only_and_no_mutable_alias(sample):
    h = history.IdleHistory("office")
    first = fetch(h, *sample)
    first["channel_values"]["messages"].value[-1].content = "tampered"
    assert h.prepare(idle)
    assert not h.prepare(idle)
    second = fetch(h, *sample)
    assert second["channel_values"]["messages"].value[-1].content == "no"
    second.clear()
    assert fetch(h, *sample) == sample[0].loads_typed(sample[1])
    assert h.hits == 1


@pytest.mark.parametrize("reason", ["other", "namespace", "channel", "mixed", "empty"])
def test_ignores_other_reads(sample, reason):
    h = history.IdleHistory("office")
    cfg = {
        "configurable": {
            "thread_id": "other" if reason == "other" else "office",
            "checkpoint_ns": "child" if reason == "namespace" else "",
        }
    }
    ids = {"channel": ["skills_metadata"], "mixed": ["messages", "other"], "empty": []}.get(reason, CHANNEL)
    fetch(h, *sample, cfg, ids)
    assert not h.prepare(idle)
    fetch(h, *sample)
    assert h.prepare(idle)
    fetch(h, *sample, cfg, ids)
    assert h.hits == 0
    fetch(h, *sample)
    assert h.hits == 1


@pytest.mark.parametrize("reason", ["new bytes", "serializer", "policy", "clear", "ttl", "late", "busy"])
def test_fallback(sample, reason):
    base, data = sample
    now = [0.0]
    h = history.IdleHistory("office", clock=lambda: now[0])
    fetch(h, base, data)
    if reason == "late":
        now[0] = history.MAX_AGE
    assert h.prepare(lambda: reason != "busy") == (reason not in ("busy", "late"))
    if reason == "serializer":
        base = type(base)()
    if reason == "policy":
        base._allowed_msgpack_modules = {("different",)}
    if reason == "clear":
        h.clear()
    if reason == "ttl":
        now[0] = history.MAX_AGE
    if reason == "new bytes":
        data = (data[0], data[1].replace(b"xxxx", b"yyyy"))
    assert fetch(h, base, data) == base.loads_typed(data)
    assert h.hits == 0


def test_reject_unsafe_or_unexpected_payloads(sample):
    from langchain_core.messages import SystemMessage
    from langgraph.checkpoint.serde.jsonplus import _DeltaSnapshot

    base, data = sample
    h = history.IdleHistory("office")
    for serializer in (
        type(base)(pickle_fallback=True),
        type(base)(__unpack_ext_hook__=base._unpack_ext_hook),
    ):
        fetch(h, serializer, data)
        assert not h.prepare(idle)
    for content in ("x", "x" * history.MIN_BYTES, "x" * history.MAX_BYTES):
        messages = [SystemMessage(content=content)]
        payload = base.dumps_typed({"channel_values": {"messages": _DeltaSnapshot(messages)}})
        assert fetch(h, base, payload) == base.loads_typed(payload)
        assert not h.prepare(idle)
    with pytest.raises(ValueError, match="aborted"), h.reading(BOUND, CHANNEL):
        h.decode(base, data)
        raise ValueError("aborted")
    assert not h.prepare(idle)


@pytest.mark.parametrize("invalidate", [True, False])
def test_slow_prepare_cannot_hold_reader_or_publish_stale_result(sample, invalidate):
    h = history.IdleHistory("office")
    expected = fetch(h, *sample)
    entered, release = Event(), Event()

    def parked():
        entered.set()
        return release.wait(5)

    with ThreadPoolExecutor(max_workers=2) as pool:
        work = pool.submit(h.prepare, parked)
        try:
            assert entered.wait(2)
            if invalidate:
                h.clear()
            else:
                assert pool.submit(fetch, h, *sample).result(timeout=2) == expected
        finally:
            release.set()
        assert not work.result(timeout=2)
    assert fetch(h, *sample) == expected
    assert h.hits == 0


def test_no_result_after_idle_failure(sample):
    h = history.IdleHistory("office")
    fetch(h, *sample)

    def fail():
        raise TimeoutError

    assert not h.prepare(fail)
    fetch(h, *sample)
    assert h.hits == 0


@pytest.mark.parametrize("phase", ["inspect", "construct", "expired", "new_read"])
def test_interruption_drops_partial_snapshot_without_changing_live_hook(sample, monkeypatch, phase):
    now = [0.0]
    h = history.IdleHistory("office", clock=lambda: now[0])
    base, data = sample
    first = fetch(h, base, data)
    hook, calls = base._unpack_ext_hook, []

    def counted(tag, payload):
        calls.append(tag)
        return hook(tag, payload)

    monkeypatch.setattr(base, "_unpack_ext_hook", counted)
    fetch(h, base, data)
    calls.clear()
    ticks = 0

    def available():
        nonlocal ticks
        ticks += 1
        if phase == "inspect":
            return ticks < 3
        if calls:
            if phase == "expired":
                now[0] += history.MAX_AGE
            elif phase == "new_read":
                with h.reading(BOUND, CHANNEL):
                    pass
            else:
                return False
        return True

    assert not h.prepare(available)
    assert len(calls) == (0 if phase == "inspect" else 1)
    assert base._unpack_ext_hook is counted
    assert fetch(h, base, data) == first
    assert h.hits == 0
    assert h.prepare(idle)
    assert fetch(h, base, data) == first
    assert h.hits == 1


def test_changed_serde_cannot_publish(sample, monkeypatch):
    h = history.IdleHistory("office")
    first = fetch(h, *sample)
    monkeypatch.setattr(history, "SERDE_SHA", "different")
    assert not h.prepare(idle)
    assert fetch(h, *sample) == first
    assert h.hits == 0


def test_overlay_if_pinned_office_source_available(sample):
    import os
    import sqlite3
    from contextlib import closing
    from types import ModuleType

    path = os.environ.get("LDM_OFFICE_CHECKPOINT_SOURCE")
    if not path:
        pytest.skip("requires the matching office web source")
    sc = ModuleType("offline_saver")
    exec(history.build_checkpoint_overlay(Path(path).read_bytes()), sc.__dict__)
    h = history.IdleHistory("office")
    with closing(sqlite3.connect(":memory:")) as conn:
        saver = sc.CompactSqliteSaver(conn)
        saver.setup()
        assert not hasattr(saver.codec, "office_history")
        saver.codec.office_history = h
        assert not hasattr(saver.codec.with_connection(conn), "office_history")
        obj = sample[0].loads_typed(sample[1])
        obj["channel_values"]["memory_contents"] = "z" * 512
        kind, value, blobs = saver.codec.encode(obj)
        encoded = kind, value
        assert len(blobs) == 1
        conn.executemany(
            "INSERT INTO hm_checkpoint_blobs (digest, type, value) VALUES (?, ?, ?)",
            [(digest, kind, value) for digest, (kind, value) in blobs.items()],
        )
        with h.reading(BOUND, CHANNEL):
            assert saver.codec.loads_typed(encoded) == obj
        assert h.prepare(idle)
        saver.codec.cache.clear()
        conn.execute("DELETE FROM hm_checkpoint_blobs")
        with pytest.raises(ValueError), h.reading(BOUND, CHANNEL):
            saver.codec.loads_typed(encoded)
        assert h.hits == 0


def test_clear_during_read_discards_in_flight_object(sample):
    h = history.IdleHistory("office")
    fetch(h, *sample)
    assert h.prepare(idle)
    with h.reading(BOUND, CHANNEL):
        h.clear()
        assert h.decode(*sample) == sample[0].loads_typed(sample[1])
    assert h.hits == 0
    assert not h.prepare(idle)
