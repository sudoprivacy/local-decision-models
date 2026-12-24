"""Office-only preparation never changes the serializer or the live database."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packaging" / "office-windows"))
import office_history_ready as history  # noqa: E402

FACTORIES = [history.IdleHistory, history.PackedHistory, history.ReceiptPairHistory]
CHANNEL = ["messages"]
BOUND = {"configurable": {"thread_id": "office", "checkpoint_ns": ""}}


def idle():
    return True


@pytest.mark.parametrize("case", [
    "ok", "no_snapshot", "no_observation", "cancelled", "error", "interrupted",
    "tool", "worker_error", "early_stop", "optional_error", "missing_hook",
])
def test_observed_answer_only_when_stream_drains(case):
    import asyncio
    import os
    from types import ModuleType, SimpleNamespace

    path = os.environ.get("LDM_OFFICE_GROUP_RECEIPT_SOURCE")
    if not path:
        pytest.skip("requires pinned office dashboard source")
    source = Path(path).with_name("dashboard_read.py").read_bytes()
    with pytest.raises(ValueError, match="unverified"):
        history.build_notice_overlay(source + b" ")
    mod = ModuleType("query_test_reader")
    exec(history.build_notice_overlay(source), mod.__dict__)

    async def run():
        seen = []

        def completed(receipt):
            seen.append(receipt)
            if case == "optional_error":
                raise ValueError("optional step failed")

        notice = mod.DashboardReadNotice()
        notice.enabled = True
        owner = None if case == "missing_hook" else SimpleNamespace(after_query=completed)
        notice.power = SimpleNamespace(_history_owner=owner)
        signal = asyncio.Event()
        notice._cancel = signal
        tail = {"error": "error", "interrupted": "hitl_required", "tool": "tool_call_chunk"}.get(case, "token")
        snapshot = {"type": "state_snapshot", "data": {"messages": []}}
        chunk = {"type": tail}

        async def source():
            if case != "no_observation":
                assert notice._signal()
            yield chunk
            if case != "no_snapshot":
                yield snapshot
            if case == "cancelled":
                signal.set()
            if case == "worker_error":
                raise ValueError("failed stream")

        received = []

        async def consume():
            async with notice.stream(source()) as stream:
                async for item in stream:
                    assert not seen
                    received.append(item)
                    if case == "early_stop":
                        return

        if case == "worker_error":
            with pytest.raises(ValueError, match="failed stream"):
                await consume()
        else:
            await consume()
        assert seen == ([notice.power] if case in ("ok", "optional_error") else [])
        if case not in ("no_snapshot", "early_stop"):
            assert received[-1] is snapshot and received[-2] is chunk

    asyncio.run(run())


@pytest.mark.parametrize("case", [
    "ok", "deferred_write", "wrong_thread", "previous_receipt", "superseded", "different_lock", "still_busy",
    "released", "no_read", "revoked", "disconnected", "other_turn", "new_read", "changed_bytes",
])
def test_idle_after_ordinary_query(tmp_path, monkeypatch, sample, case):
    import asyncio
    from types import SimpleNamespace as Obj

    async def run():
        binding, marker = tmp_path / "binding", tmp_path / "flag"
        binding.write_bytes(b"local")
        marker.write_bytes(history.receipt_marker(_PILOT_SCOPE, b"local"))
        owner = history.RegisteredHistory(_PILOT_SCOPE, marker, binding, b"local")
        saver = Obj(codec=Obj(), _office_history_sha=history.CHECKPOINT_SHA)
        harness = Obj(_checkpointer_instance=Obj(_checkpointer=saver))
        lock = asyncio.Lock()
        locks = {("desk", "office"): lock}
        manager = Obj(get_agent=lambda _: harness, _thread_execution_locks=locks)
        receipt = Obj(actor=1, agent="desk", thread="office", session="session", model="model", used=False,
                      manager=manager, message="first", _session=lambda: True)
        await lock.acquire()
        owner.arm(receipt)
        h = saver.codec.office_history
        if case != "no_read":
            first = fetch(h, *sample)
        if case == "deferred_write":
            receipt.used = True
        if case == "wrong_thread":
            receipt.thread = "another"
        if case == "previous_receipt":
            h.wake_receipt = lambda: None
        if case == "superseded":
            h._foreground = object()
        if case == "different_lock":
            locks[("desk", "office")] = asyncio.Lock()
        if case == "released":
            lock.release()

        loop = asyncio.get_running_loop()
        timers, queue = [], []
        with monkeypatch.context() as p:
            p.setattr(loop, "call_later", lambda delay, fn: timers.append((delay, fn)))
            p.setattr(loop, "run_in_executor", lambda pool, work: queue.append(work))
            owner.after_query(receipt)
            if case in ("deferred_write", "wrong_thread", "previous_receipt", "superseded",
                        "different_lock", "released", "no_read"):
                assert not timers
                owner.close()
                return
            (delay, start), = timers
            assert 0 < delay < 1 and not queue
            if case != "still_busy":
                lock.release()
            start()
            if case == "still_busy":
                assert not queue
                owner.close()
                return
            task, = queue
            if case == "revoked":
                binding.write_bytes(b"other")
            if case == "disconnected":
                owner.close()
            if case == "other_turn":
                h._foreground = object()
            if case == "new_read":
                fetch(h, *sample)
            task()
        base, data = sample
        if case == "changed_bytes":
            other = base.loads_typed(data)
            other["channel_values"]["messages"].value[0].content = "y" * history.MIN_BYTES
            data = base.dumps_typed(other)
        decoded = fetch(h, base, data)
        assert decoded == base.loads_typed(data)
        assert decoded is not first
        assert h.hits == int(case == "ok")
        fetch(h, base, data)
        assert h.hits == int(case == "ok")
        owner.close()

    asyncio.run(run())


def test_unrecognized_source_and_missing_binding():
    with pytest.raises(ValueError, match="unverified"):
        history.build_checkpoint_overlay(b"class CompactSqliteSaver: pass")
    with pytest.raises(ValueError, match="thread"):
        history.IdleHistory(" ")


@pytest.mark.parametrize("factory", FACTORIES)
def test_no_hidden_reads_or_error_masking(factory):
    h = factory("office")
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
@pytest.mark.parametrize("factory", FACTORIES)
def test_ignores_other_reads(factory, sample, reason):
    h = factory("office")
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
@pytest.mark.parametrize("factory", FACTORIES)
def test_fallback(factory, sample, reason):
    base, data = sample
    now = [0.0]
    h = factory("office", clock=lambda: now[0])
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


@pytest.mark.parametrize("factory", FACTORIES)
def test_reject_unsafe_or_unexpected_payloads(factory, sample):
    from langchain_core.messages import SystemMessage
    from langgraph.checkpoint.serde.jsonplus import _DeltaSnapshot

    base, data = sample
    h = factory("office")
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
@pytest.mark.parametrize("factory", FACTORIES)
def test_slow_prepare_cannot_hold_reader_or_publish_stale_result(factory, sample, invalidate):
    h = factory("office")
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


@pytest.mark.parametrize("factory", FACTORIES)
def test_no_result_after_idle_failure(factory, sample):
    h = factory("office")
    fetch(h, *sample)

    def fail():
        raise TimeoutError

    assert not h.prepare(fail)
    fetch(h, *sample)
    assert h.hits == 0


@pytest.mark.parametrize("cancel", [False, True])
def test_slice_yield_rechecks_worker_and_never_blocks_the_live_reader(sample, monkeypatch, cancel):
    from types import SimpleNamespace

    h = history.PackedHistory("office", clock=lambda: 0)
    expected = fetch(h, *sample)
    yielded = []
    tick = 0

    def clock():
        nonlocal tick
        tick += 2 * history.PREPARE_SLICE
        return tick

    def handoff(seconds):
        assert not h._lock.locked()
        yielded.append(seconds)

    monkeypatch.setattr(history, "time", SimpleNamespace(monotonic=clock, sleep=handoff))
    assert h.prepare(lambda: not cancel or not yielded) == (not cancel)
    assert yielded and set(yielded) == {0.001}
    count = len(yielded)
    assert fetch(h, *sample) == expected
    assert len(yielded) == count
    assert h.hits == int(not cancel)


@pytest.mark.parametrize("phase", ["inspect", "construct", "expired", "new_read"])
@pytest.mark.parametrize("factory", FACTORIES)
def test_interruption_drops_partial_snapshot_without_changing_live_hook(factory, sample, monkeypatch, phase):
    now = [0.0]
    h = factory("office", clock=lambda: now[0])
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


@pytest.mark.parametrize("factory", FACTORIES)
def test_changed_serde_cannot_publish(factory, sample, monkeypatch):
    h = factory("office")
    first = fetch(h, *sample)
    monkeypatch.setattr(history, "SERDE_SHA", "different")
    assert not h.prepare(idle)
    assert fetch(h, *sample) == first
    assert h.hits == 0


@pytest.mark.parametrize("factory", FACTORIES)
def test_overlay_if_pinned_office_source_available(factory, sample):
    import os
    import sqlite3
    from contextlib import closing
    from types import ModuleType

    path = os.environ.get("LDM_OFFICE_CHECKPOINT_SOURCE")
    if not path:
        pytest.skip("requires the matching office web source")
    sc = ModuleType("offline_saver")
    exec(history.build_checkpoint_overlay(Path(path).read_bytes()), sc.__dict__)
    h = factory("office")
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


@pytest.mark.parametrize("factory", FACTORIES)
def test_clear_during_read_discards_in_flight_object(factory, sample):
    h = factory("office")
    fetch(h, *sample)
    assert h.prepare(idle)
    with h.reading(BOUND, CHANNEL):
        h.clear()
        assert h.decode(*sample) == sample[0].loads_typed(sample[1])
    assert h.hits == 0
    assert not h.prepare(idle)


@pytest.mark.parametrize("factory", [history.PackedHistory, history.ReceiptPairHistory])
def test_packed_history_rebuilds_every_message_and_private_container(sample, factory):
    from langchain_core.messages import AIMessage, HumanMessage
    from langgraph.checkpoint.serde.jsonplus import _DeltaSnapshot

    base, _ = sample
    h = factory("office")
    payload = base.dumps_typed({"channel_values": {"messages": _DeltaSnapshot([
        HumanMessage(content="x" * history.MIN_BYTES, id="human", additional_kwargs={"nested": [{"ok": 1}]}),
        AIMessage(content="reply", id="ack", response_metadata={"timing": [1, 2]}, extra_marker="nested"),
    ])}})
    original = base.loads_typed(payload)
    for i in range(3):
        result = fetch(h, base, payload)
        assert h.hits == i
        if i == 0:
            assert h.prepare(idle)
        assert base.dumps_typed(result) == base.dumps_typed(original)
        messages = result["channel_values"]["messages"].value
        for new, old in zip(messages, original["channel_values"]["messages"].value, strict=True):
            assert type(new) is type(old) and new.__getstate__() == old.__getstate__()
        messages[0].additional_kwargs["nested"][0]["ok"] = 0
        messages[1].response_metadata["timing"].clear()
        messages[1].__pydantic_fields_set__.clear()
        messages[1].__pydantic_extra__.clear()
        messages.clear()
    assert isinstance(h._slot[1], bytes)
    if factory is history.PackedHistory:
        assert isinstance(h._slot[3], bytes)
    else:
        assert h._slot[3] is None
        assert fetch(h, base, payload) == original and h.hits == 2
        assert h.prepare(idle)
        assert fetch(h, base, payload) == original and h.hits == 3


@pytest.mark.parametrize("reason", [
    "thread", "channel", "nested", "changed", "expired", "reset", "interrupted", "different_serializer",
])
def test_packed_scope_invalidations(sample, reason):
    clock = [0.0]
    h = history.PackedHistory("office", clock=lambda: clock[0])
    base, data = sample
    if reason == "interrupted":
        with pytest.raises(ValueError, match="aborted"), h.reading(BOUND, CHANNEL):
            h.decode(base, data)
            raise ValueError("aborted")
    else:
        fetch(h, base, data)
        assert h.prepare(idle)
    cfg, channels = BOUND, CHANNEL
    if reason == "thread":
        cfg = {"configurable": {"thread_id": "other"}}
    if reason == "channel":
        channels = ["messages", "other"]
    if reason == "nested":
        cfg = {"configurable": {"thread_id": "office", "checkpoint_ns": "sub"}}
    if reason == "changed":
        data = data[0], data[1].replace(b"xxxx", b"yyyy")
    if reason == "expired":
        clock[0] = history.MAX_AGE
    if reason == "reset":
        h.clear()
    if reason == "different_serializer":
        base = type(base)()
    assert fetch(h, base, data, cfg, channels) == base.loads_typed(data)
    assert h.hits == 0


@pytest.mark.parametrize("factory", [history.PackedHistory, history.ReceiptPairHistory])
def test_packed_read_does_not_extend_ttl(sample, factory):
    clock = [0.0]
    h = factory("office", clock=lambda: clock[0])
    for tick in [0, history.MAX_AGE - 0.5, history.MAX_AGE]:
        clock[0] = tick
        fetch(h, *sample)
        if tick == 0:
            assert h.prepare(idle)
    assert h.hits == 1


def test_packed_falls_back_on_optional_error_and_never_swallows_corruption(sample, monkeypatch):
    h = history.PackedHistory("office")
    base, data = sample
    expected = fetch(h, base, data)
    assert h.prepare(idle)

    def rejected(*_):
        raise ValueError("unsupported")

    monkeypatch.setattr(history, "_unpack_messages", rejected)
    monkeypatch.setattr(history, "_pack_messages", rejected)
    assert fetch(h, base, data) == expected
    assert h.hits == 0 and not h.prepare(idle) and h._slot is None
    with pytest.raises(ValueError):
        fetch(h, base, ("msgpack", data[1][:-1]))


@pytest.mark.parametrize("case", ["already_done", "other", "late", "cold", "shutdown", "wrong_loop", "fast"])
def test_background_skips_unusable_windows(sample, monkeypatch, case):
    import asyncio

    async def run():
        h = history.PackedHistory("office")
        if case != "cold":
            fetch(h, *sample)
        loop = asyncio.get_running_loop()
        alternate = asyncio.new_event_loop()
        try:
            result = (alternate if case == "wrong_loop" else loop).create_future()
            if case == "already_done":
                result.set_result(True)
            attempts = []

            def submit(*args):
                attempts.append(args)
                raise RuntimeError("executor shutting down")

            monkeypatch.setattr(loop, "run_in_executor", submit)
            thread = "different" if case == "other" else "office"
            with h.during_readback(thread, result, timeout=0 if case == "late" else 4):
                if case != "fast":
                    await asyncio.sleep(2 * history.PREPARE_DELAY)
                if not result.done():
                    result.set_result(True)
            if case == "fast":
                await asyncio.sleep(2 * history.PREPARE_DELAY)
            assert result.result() is True
            assert len(attempts) == int(case == "shutdown")
            assert h.hits == 0
        finally:
            alternate.close()

    asyncio.run(run())


@pytest.mark.parametrize("elapsed", [0.004, 0.065, 0.110, 0.124, 0.126])
@pytest.mark.parametrize("cancel", [False, True])
def test_pair_does_not_compete_with_quick_results_or_leave_an_early_timer(sample, monkeypatch, elapsed, cancel):
    import asyncio
    from types import SimpleNamespace

    async def run():
        h = history.ReceiptPairHistory("office")
        fetch(h, *sample)
        calls = []
        loop = asyncio.get_running_loop()
        result = loop.create_future()
        now = [10.0]

        def later(delay, callback):
            handle = asyncio.Handle(callback, (), loop)
            calls.append((delay, callback, handle))
            return handle

        queued = []
        with monkeypatch.context() as patch:
            patch.setattr(history, "time", SimpleNamespace(
                perf_counter=lambda: now[0], get_clock_info=lambda _: SimpleNamespace(resolution=0.015625)))
            patch.setattr(loop, "call_later", later)
            patch.setattr(loop, "run_in_executor", lambda *args: queued.append(args))
            with h.during_readback("office", result, timeout=4):
                assert len(calls) == 1 and calls[0][0] == history.PAIR_DELAY
                now[0] += elapsed
                calls[0][1]()  # Simulate early dispatch even for sub-tick differences.
                ready = elapsed >= history.PAIR_DELAY
                assert len(queued) == h.submissions == int(ready)
                if not ready:
                    assert len(calls) == 2 and calls[1][0] >= 0.015625
                if cancel:
                    result.cancel()
                else:
                    result.set_result(True)
                now[0] += 1
                calls[-1][1]()  # A completion already queued wins even before its callback.
                assert len(queued) == int(ready)
            assert calls[-1][2].cancelled() and result.done() and result.cancelled() is cancel
            if queued:
                assert not queued[0][2]()  # Work still queued after exit cannot run.

    asyncio.run(run())


@pytest.mark.parametrize(("age_ms", "timeout", "delay_ms"), [
    (0, 4, 325), (175, 4, 150), (240, 4, 125), (900, 4, 125),
    (-10, 4, None), (0, 0.25, None), (175, 0.14, None),
])
def test_pair_discounts_elapsed_ack_turn_without_moving_result_or_expiry(
    sample, monkeypatch, age_ms, timeout, delay_ms
):
    import asyncio
    from types import SimpleNamespace

    async def run():
        h = history.ReceiptPairHistory("office")
        fetch(h, *sample)
        loop = asyncio.get_running_loop()
        result = loop.create_future()
        calls, submissions = [], []
        stamp = [10.0]

        def later(delay, callback):
            handle = asyncio.Handle(callback, (), loop)
            calls.append((delay, callback, handle))
            return handle

        clock = SimpleNamespace(perf_counter=lambda: stamp[0], perf_counter_ns=lambda: int(stamp[0] * 1e9),
                                get_clock_info=lambda _: SimpleNamespace(resolution=0.015625))
        with monkeypatch.context() as patch:
            patch.setattr(history, "time", clock)
            patch.setattr(loop, "call_later", later)
            patch.setattr(loop, "run_in_executor", lambda *args: submissions.append(args))
            accepted = clock.perf_counter_ns() - age_ms * 1_000_000
            with h.during_readback("office", result, timeout=timeout, accepted_ns=accepted):
                if delay_ms is None:
                    assert not calls
                else:
                    assert len(calls) == 1 and calls[0][0] == pytest.approx(delay_ms / 1000)
                    stamp[0] += (delay_ms - 1) / 1000
                    calls[0][1]()  # a coarse Windows timer may return early
                    assert len(calls) == 2 and not submissions
                result.set_result(False)
                stamp[0] += 1
                if calls:
                    calls[-1][1]()
            assert result.result() is False and not submissions and not h.submissions
            assert not calls or calls[-1][2].cancelled()

    asyncio.run(run())


@pytest.mark.parametrize("cancel", [False, True])
def test_readback_completes_while_optional_work_is_parked(sample, monkeypatch, cancel):
    import asyncio

    async def run():
        h = history.PackedHistory("office")
        before = fetch(h, *sample)
        loop = asyncio.get_running_loop()
        entered, finished = asyncio.Event(), asyncio.Event()
        release = Event()
        result = loop.create_future()

        def parked(base, raw, available):
            loop.call_soon_threadsafe(entered.set)
            try:
                release.wait(4)
                return b"must never be delivered"
            finally:
                loop.call_soon_threadsafe(finished.set)

        monkeypatch.setattr(h, "_prepare", parked)
        try:
            with h.during_readback("office", result, timeout=4):
                await asyncio.wait_for(entered.wait(), timeout=2)
                if cancel:
                    result.cancel()
                else:
                    result.set_result(True)
                await asyncio.wait((result,), timeout=2)
            assert result.done() and result.cancelled() is cancel
            assert not finished.is_set()
            assert fetch(h, *sample) == before and h.hits == 0
        finally:
            release.set()
            await asyncio.wait_for(finished.wait(), timeout=2)

    asyncio.run(run())


def test_queued_work_cannot_consume_new_turn_or_retain_failed_wait(sample, monkeypatch):
    import asyncio

    async def run():
        h = history.PackedHistory("office")
        fetch(h, *sample)
        loop = asyncio.get_running_loop()
        result = loop.create_future()
        queued = []

        def hold(_, fn, *args):
            queued.append((fn, args))

        monkeypatch.setattr(loop, "run_in_executor", hold)
        with pytest.raises(TimeoutError), h.during_readback("office", result, timeout=4):
            await asyncio.sleep(2 * history.PREPARE_DELAY)
            raise TimeoutError
        assert not result.done()
        fetch(h, *sample)
        fn, args = queued.pop()
        assert not fn(*args)
        assert h.prepare(idle)
        assert fetch(h, *sample) and h.hits == 1
        result.cancel()

    asyncio.run(run())


def test_receipt_source_refuses_unknown_version():
    with pytest.raises(ValueError, match="unverified"):
        history.build_receipt_overlay(b"new host")
    with pytest.raises(ValueError, match="mode"):
        history.ReceiptHistory(1, "agent", "office", "key", "home", prepare_pair="false")


@pytest.fixture
def snapshot_store(sample):
    import os
    import sqlite3
    from contextlib import closing
    from types import ModuleType

    path = os.environ.get("LDM_OFFICE_CHECKPOINT_SOURCE")
    if not path:
        pytest.skip("requires the matching office web source")
    sc = ModuleType("head_saver")
    exec(history.build_checkpoint_overlay(Path(path).read_bytes()), sc.__dict__)
    with closing(sqlite3.connect(":memory:", check_same_thread=False)) as db:
        saver = sc.CompactSqliteSaver(db, serde=sample[0])
        saver.setup()
        h = saver.codec.office_history = history.ReceiptPairHistory("office")
        obj = sample[0].loads_typed(sample[1])
        obj["channel_values"]["memory_contents"] = "Z" * 512
        obj["id"] = "01"
        yield saver, h, obj


@pytest.mark.parametrize("channels", [["messages", "files"], ("files", "messages")])
def test_graph_walk_reuses_only_newest_message_seed_and_reads_live_file_writes(snapshot_store, channels):
    from copy import deepcopy

    from langgraph.checkpoint.serde.jsonplus import _DeltaSnapshot

    saver, h, latest = snapshot_store
    root = {"id": "00", "channel_values": {"files": _DeltaSnapshot({"a": "start"})}}
    parent = saver.put(BOUND, root, {}, {})
    older = deepcopy(latest)
    older["channel_values"]["messages"].value[-1].content = "old"
    parent = saver.put(parent, older, {}, {})
    latest["id"] = "02"
    parent = saver.put(parent, latest, {}, {})
    cfg = saver.put(parent, {"id": "03", "channel_values": {}}, {}, {})
    h.clear()

    def walk():
        return saver.get_delta_channel_history(config=cfg, channels=channels)

    first = walk()
    assert first["files"]["seed"] == root["channel_values"]["files"]
    assert first["messages"]["seed"] == latest["channel_values"]["messages"]
    assert h.prepare_next(idle, h._generation)
    saver.put_writes(parent, [("files", {"a": "current"})], "file-edit")
    saver.put_writes(parent, [("messages", ["new delta"])], "new-message")
    second = walk()
    assert h.hits == 1
    assert second["files"]["writes"] == [("file-edit", "files", {"a": "current"})]
    assert second["messages"]["writes"] == [("new-message", "messages", ["new delta"])]
    assert second == walk() and h.hits == 1
    assert second["messages"]["seed"] == first["messages"]["seed"]
    assert second["messages"]["seed"] is not first["messages"]["seed"]


@pytest.mark.parametrize("cfg, channels", [
    (BOUND, ["files"]), (BOUND, ["files", "messages", "other"]), (BOUND, ["messages", "messages"]),
    ({"configurable": {"thread_id": "another"}}, ["messages", "files"]),
    ({"configurable": {"thread_id": "office", "checkpoint_ns": "child"}}, ["files", "messages"]),
])
def test_unrelated_walk_does_not_use_or_displace_next_turn(sample, cfg, channels):
    h = history.ReceiptPairHistory("office")
    first = fetch(h, *sample)
    assert h.prepare_next(idle, h._generation)
    assert fetch(h, *sample, cfg, channels) == first and h.hits == 0
    assert fetch(h, *sample, BOUND, ["messages", "files"]) == first and h.hits == 1


@pytest.mark.parametrize("factory", FACTORIES)
def test_checkpoint_with_embedded_file_data_never_prepared(sample, factory):
    base, data = sample
    obj = base.loads_typed(data)
    obj["channel_values"]["files"] = {"example": "contents"}
    h = factory("office")
    for channels in (CHANNEL, ["messages", "files"]):
        assert fetch(h, base, base.dumps_typed(obj), BOUND, channels) == obj
        assert not h.prepare(idle)
        if isinstance(h, history.ReceiptPairHistory):
            assert not h.prepare_next(idle, h._generation)
        assert h.hits == 0


def test_head_snapshot_committed_bytes_make_two_separate_reads(snapshot_store):
    saver, h, obj = snapshot_store
    config = saver.put(BOUND, obj, {}, {})
    assert h.prepare(idle)
    # Explicit historical reads must not spend a copy for the live conversation.
    assert saver.get_tuple(config).checkpoint == obj and h.hits == 0
    first = saver.get_tuple(BOUND).checkpoint
    assert first == obj and h.hits == 1
    first["channel_values"]["messages"].value[0].content = "edited"
    assert saver.get_tuple(BOUND).checkpoint == obj and h.hits == 2
    assert saver.get_tuple(BOUND).checkpoint == obj and h.hits == 2


@pytest.mark.parametrize("case", [
    "ready", "other_session", "no_slot", "already_prepared", "turn_before_timer",
    "turn_in_queue", "turn_in_decode", "generation", "deadline", "detached", "closed",
    "expired", "rotated", "late_revocation", "different_bytes", "loop_shutdown",
])
def test_idle_after_delivery_only_prepares_one_current_seed(tmp_path, sample, case, monkeypatch):
    import asyncio
    from types import SimpleNamespace as Obj

    async def run():
        path, binding = tmp_path / "flag", tmp_path / "binding"
        binding.write_bytes(b"local")
        path.write_bytes(history.receipt_marker(_PILOT_SCOPE, b"local"))
        owner = history.RegisteredHistory(_PILOT_SCOPE, path, binding, b"local")
        saver = Obj(codec=Obj(), _office_history_sha=history.CHECKPOINT_SHA)
        harness = Obj(_checkpointer_instance=Obj(_checkpointer=saver))
        req = Obj(actor=1, agent="desk", thread="office", session="session", model="model",
                  manager=Obj(get_agent=lambda _: harness), _session=lambda: True)
        owner.arm(req)
        h = saver.codec.office_history
        now = [0.]
        h._clock = lambda: now[0]
        base, data = sample
        if case != "no_slot":
            fetch(h, *sample)
        if case == "already_prepared":
            assert h.prepare(idle)
        if case == "other_session":
            req.session = "unrelated"
        loop = asyncio.get_running_loop()
        timers, queue = [], []

        def queue_work(pool, task):
            if case == "loop_shutdown":
                raise RuntimeError("closed")
            queue.append(task)

        def interrupt(*args):
            h._foreground = object()
            return decode(*args)

        decode = history._idle_decode
        with monkeypatch.context() as patch:
            patch.setattr(loop, "call_later", lambda delay, fn: timers.append((delay, fn)))
            patch.setattr(loop, "run_in_executor", queue_work)
            owner.after_delivery(req)
            if case in ("other_session", "no_slot", "already_prepared"):
                assert not timers
                owner.close()
                return
            (delay, fire), = timers
            now[0] = delay
            assert 0 < delay < 1
            if case == "turn_before_timer":
                h._foreground = object()
            if case == "closed":
                owner.close()
            fire()
            if case in ("turn_before_timer", "closed", "loop_shutdown"):
                assert not queue
            else:
                task, = queue
                if case == "turn_in_queue":
                    h._foreground = object()
                elif case == "turn_in_decode":
                    patch.setattr(history, "_idle_decode", interrupt)
                elif case == "generation":
                    fetch(h, *sample)
                elif case == "deadline":
                    now[0] = 1.01
                elif case == "detached":
                    saver.codec.office_history = None
                elif case == "rotated":
                    binding.write_bytes(b"changed")
                task()
                if case == "late_revocation":
                    path.unlink()
                elif case == "expired":
                    now[0] = history.MAX_AGE
                elif case == "different_bytes":
                    data = data[0], data[1].replace(b"xxxx", b"zzzz")
        expected = base.loads_typed(data)
        value = fetch(h, base, data)
        assert value == expected and h.hits == int(case == "ready")
        value["channel_values"]["messages"].value[0].content = "changed"
        assert fetch(h, base, data) == expected and h.hits == int(case == "ready")
        owner.close()

    asyncio.run(run())


def test_head_snapshot_available_to_next_delta_read(snapshot_store):
    saver, h, obj = snapshot_store
    saver.put(BOUND, obj, {}, {})
    h.clear()
    assert not h.prepare(idle)
    assert saver.get_tuple(BOUND).checkpoint == obj
    assert h.prepare(idle)
    delta = {"id": "02", "channel_values": {"memory_contents": "b" * 700}}
    saver.put(BOUND, delta, {}, {})
    assert saver.get_tuple(BOUND).checkpoint == delta and h.hits == 0
    _, envelope, _ = saver.codec.encode(obj)
    with h.reading(BOUND, CHANNEL):
        assert saver.codec.loads_typed(("harness-checkpoint-v1", envelope)) == obj
    assert h.hits == 1


@pytest.mark.parametrize("case", ["other", "child", "rollback", "compact_off", "no_snapshot"])
def test_head_snapshot_ignores_unrelated_or_failed_writes(snapshot_store, case):
    import sqlite3

    saver, h, obj = snapshot_store
    bound = {"configurable": dict(BOUND["configurable"])}
    if case == "other":
        bound["configurable"]["thread_id"] = "elsewhere"
    elif case == "child":
        bound["configurable"]["checkpoint_ns"] = "child"
    elif case == "compact_off":
        saver.compact = False
    elif case == "no_snapshot":
        obj["channel_values"]["messages"] = ["y" * history.MIN_BYTES]
    else:
        saver.conn.execute("CREATE TRIGGER fail BEFORE INSERT ON checkpoints BEGIN SELECT RAISE(ABORT,'test'); END")
        with pytest.raises(sqlite3.IntegrityError):
            saver.put(bound, obj, {}, {})
        assert not h.prepare(idle) and saver.get_tuple(BOUND) is None
        return
    saver.put(bound, obj, {}, {})
    assert not h.prepare(idle)
    assert saver.get_tuple(bound).checkpoint == obj
    assert not h.prepare(idle) and h.hits == 0


def test_head_snapshot_cannot_mask_missing_external_field(snapshot_store):
    saver, h, obj = snapshot_store
    saver.put(BOUND, obj, {}, {})
    assert h.prepare(idle)
    saver.conn.execute("DELETE FROM hm_checkpoint_blobs")
    saver.conn.commit()
    with pytest.raises(ValueError, match="Missing checkpoint"):
        saver.get_tuple(BOUND)
    assert h.hits == 0


def test_head_snapshot_rechecks_original_bytes(snapshot_store):
    saver, h, obj = snapshot_store
    saver.put(BOUND, obj, {}, {})
    assert h.prepare(idle)
    obj["channel_values"]["messages"].value[-1].content = "newer"
    kind, raw, _ = saver.codec.encode(obj)
    saver.conn.execute("UPDATE checkpoints SET type=?, checkpoint=?", (kind, raw))
    saver.conn.commit()
    assert saver.get_tuple(BOUND).checkpoint == obj
    assert h.hits == 0


def test_head_snapshot_unavailable_after_registration_changes(snapshot_store):
    saver, h, obj = snapshot_store
    saver.put(BOUND, obj, {}, {})
    assert h.prepare(idle)
    h.use_when = lambda: False
    assert saver.get_tuple(BOUND).checkpoint == obj
    assert h.hits == 0
    h.use_when = idle
    assert saver.get_tuple(BOUND).checkpoint == obj
    assert h.hits == 0


def test_head_snapshot_cannot_repopulate_a_detached_scope(snapshot_store, monkeypatch):
    saver, h, obj = snapshot_store
    encode = saver.codec.encode

    def cancelled(checkpoint):
        data = encode(checkpoint)
        h.clear()
        return data

    monkeypatch.setattr(saver.codec, "encode", cancelled)
    saver.put(BOUND, obj, {}, {})
    assert not h.prepare(idle)
    assert saver.get_tuple(BOUND).checkpoint == obj
    assert h.hits == 0


def test_head_snapshot_optional_failure_preserves_committed_result(snapshot_store, monkeypatch):
    saver, h, obj = snapshot_store

    def unavailable(*args):
        raise RuntimeError("after commit")

    monkeypatch.setattr(h, "remember_head", unavailable)
    assert saver.put(BOUND, obj, {}, {})["configurable"]["checkpoint_id"] == "01"
    assert not h.prepare(idle)
    assert saver.get_tuple(BOUND).checkpoint == obj


def test_head_snapshot_cannot_advance_after_an_incomplete_read(snapshot_store):
    saver, h, obj = snapshot_store
    saver.put(BOUND, obj, {}, {})
    assert h.prepare(idle)
    saver.conn.execute("UPDATE checkpoints SET metadata=?", (b"{",))
    saver.conn.commit()
    with pytest.raises(ValueError):
        saver.get_tuple(BOUND)
    assert not h.prepare(idle) and h._slot is None
    saver.conn.execute("UPDATE checkpoints SET metadata=?", (b"{}",))
    saver.conn.commit()
    hits = h.hits
    assert saver.get_tuple(BOUND).checkpoint == obj and h.hits == hits


def test_pair_rechecks_bytes_between_first_and_second_consumption(sample):
    h = history.ReceiptPairHistory("office")
    base, data = sample
    fetch(h, base, data)
    assert h.prepare(idle)
    assert fetch(h, base, data) == base.loads_typed(data) and h.hits == 1
    changed = data[0], data[1].replace(b"xxxx", b"yyyy")
    assert fetch(h, base, changed) == base.loads_typed(changed)
    assert fetch(h, base, data) == base.loads_typed(data)
    assert h.hits == 1


def test_pair_cancel_during_second_copy_discards_both(sample, monkeypatch):
    h = history.ReceiptPairHistory("office")
    base, data = sample
    expected = fetch(h, base, data)
    unpack = history._unpack_messages
    attempted = []

    def cancel(raw, packed, available):
        attempted.append(available())
        return unpack(raw, packed, lambda: False)

    monkeypatch.setattr(history, "_unpack_messages", cancel)
    assert not h.prepare(idle)
    assert attempted == [True] and h._slot is None
    assert fetch(h, base, data) == expected and h.hits == 0


@pytest.mark.parametrize("item", ["actor", "agent", "thread", "session", "model"])
def test_receipt_never_arms_a_different_owner(item):
    from types import SimpleNamespace

    attrs = dict(actor=1, agent="agent", thread="office", session="session", model="home")
    owner = history.ReceiptHistory(**attrs)
    attrs[item] = True if item == "actor" else "other"
    receipt = SimpleNamespace(**attrs)
    assert not owner.matches(receipt)
    owner.arm(receipt)
    with owner.waiting(receipt, None, 4):
        assert owner._history is None
    owner.close()


@pytest.mark.parametrize("prepare_pair", [False, True])
def test_receipt_detachment_and_rebinding(sample, monkeypatch, prepare_pair):
    import asyncio
    from types import SimpleNamespace as Obj

    async def run():
        attrs = dict(actor=1, agent="agent", thread="office", session="session", model="home")
        owner = history.ReceiptHistory(**attrs, prepare_pair=prepare_pair)
        saver = Obj(codec=Obj())
        harness = Obj(_checkpointer_instance=Obj(_checkpointer=saver))
        receipt = Obj(manager=Obj(get_agent=lambda _: harness), _session=lambda: None, **attrs)
        owner.arm(receipt)
        assert owner._history is None
        saver._office_history_sha = history.CHECKPOINT_SHA
        owner.arm(receipt)
        old = saver.codec
        h = old.office_history
        assert type(h) is (history.ReceiptPairHistory if prepare_pair else history.PackedHistory)
        fetch(h, *sample)
        timer = owner._timer
        owner.arm(receipt)
        assert old.office_history is h and timer is owner._timer
        result = asyncio.get_running_loop().create_future()
        with owner.waiting(receipt, result, 4):
            await asyncio.sleep(2 * history.PREPARE_DELAY)
        assert h.prepare(idle)  # No session, so no background work.
        saver.codec = Obj()
        monkeypatch.setattr(history, "MAX_AGE", 0.02)
        owner.arm(receipt)
        assert timer.cancelled() and old.office_history is None and h._slot is None
        assert saver.codec.office_history is not None
        await asyncio.sleep(0.1)
        assert saver.codec.office_history is None
        owner.arm(receipt)
        other = saver.codec.office_history = object()
        owner.close()
        owner.arm(receipt)
        assert saver.codec.office_history is other and owner._history is None
        result.cancel()

    asyncio.run(run())


@pytest.mark.parametrize(("prepare_pair", "saved_ms", "expected_hits"), [
    (False, 0, 1), (True, 0, 0), (True, 225, 1),
])
@pytest.mark.parametrize("group", [False, True])
def test_receipt_wait_preserves_access_and_delivery_if_pinned_host_available(
    sample, prepare_pair, saved_ms, expected_hits, group
):
    import asyncio
    import os
    import time
    from contextlib import asynccontextmanager
    from types import ModuleType
    from types import SimpleNamespace as Obj

    path = os.environ.get("LDM_OFFICE_GROUP_RECEIPT_SOURCE" if group else "LDM_OFFICE_RECEIPT_SOURCE")
    if not path:
        pytest.skip("requires the matching office receipt source")
    rc = ModuleType("candidate_receipt")
    exec(history.build_receipt_overlay(Path(path).read_bytes(), group=group), rc.__dict__)

    @asynccontextmanager
    async def lock(*_):
        yield

    async def session(_, key, locked):
        assert key == "key"
        return await locked()

    async def run(owner, verified):
        saver = Obj(codec=Obj(), _office_history_sha=history.CHECKPOINT_SHA)
        harness = Obj(_checkpointer_instance=Obj(_checkpointer=saver))
        manager = Obj(get_agent=lambda _: harness, _thread_execution_lock=lock)
        if owner is not None:
            manager.office_receipt_history = owner
        auth = Obj(user_id=1, agent_id="agent", thread_id="office", session_key="key", channel_type="dashboard")
        gateway = Obj(channel_manager=Obj(run_in_session=session), dashboard_channel_id="dash",
                      require_session=lambda *_: auth)
        r = rc.DashboardPowerReceipt(manager, gateway, 1, "agent", "office", "key", "home", "request")
        delivered = []

        async def deliver(text):
            delivered.append(text)

        r._deliver = deliver
        # Hold worker time fixed, varying only time spent saving the ACK.
        r._origin = time.perf_counter_ns() - saved_ms * 1_000_000
        r._times = {}
        enabled = isinstance(owner, history.ReceiptHistory)
        if enabled:
            h = saver.codec.office_history
            fetch(h, *sample)
        loop = asyncio.get_running_loop()
        result = loop.create_future()
        loop.call_later(0.2 if enabled else 0, result.set_result, verified)
        await r._complete("lamp", True, result, "key")
        assert result.result() is verified and len(delivered) == 1
        if enabled:
            assert fetch(h, *sample) == sample[0].loads_typed(sample[1])
            assert h.hits == h.submissions == expected_hits
            owner.close()
            assert saver.codec.office_history is None
        return delivered

    for verified in (True, False):
        owner = history.ReceiptHistory(1, "agent", "office", "key", "home", prepare_pair=prepare_pair)
        ordinary = asyncio.run(run(None, verified))
        assert ordinary == asyncio.run(run(owner, verified)) == asyncio.run(run(object(), verified))


_PILOT_SCOPE = (1, "desk", "office", "session", "model")


@pytest.mark.parametrize("condition", [
    "missing", "expired", "unbounded", "mismatch", "extra", "directory", "relative",
])
def test_receipt_pilot_requires_local_opt_in(tmp_path, condition):
    import time

    deadline = int(time.time() + {"expired": -1, "unbounded": 3600}.get(condition, 300))
    path = tmp_path / "pilot"
    data = history.pilot_marker(_PILOT_SCOPE, deadline)
    assert b"desk" not in data and b"session" not in data
    if condition == "mismatch":
        data = history.pilot_marker((2, *_PILOT_SCOPE[1:]), deadline)
    if condition == "directory":
        path.mkdir()
    elif condition != "missing":
        path.write_bytes(data + (b"x" if condition == "extra" else b""))
    owner = history.ReceiptPilot(_PILOT_SCOPE, path.name if condition == "relative" else path, deadline)
    assert owner._scope is None and not owner._enabled()
    assert not history.install_pilot(tmp_path, tmp_path, owner)


@pytest.mark.parametrize("stop", ["removed", "changed", "wall", "elapsed", "session", "timer"])
def test_receipt_pilot_can_stop_without_consuming_worker(tmp_path, stop):
    import asyncio
    import time
    from types import SimpleNamespace as Obj

    async def run():
        path = tmp_path / "pilot"
        expiry = int(time.time() + 300)
        path.write_bytes(history.pilot_marker(_PILOT_SCOPE, expiry))
        owner = history.ReceiptPilot(_PILOT_SCOPE, path, expiry)
        saver = Obj(codec=Obj(), _office_history_sha=history.CHECKPOINT_SHA)
        harness = Obj(_checkpointer_instance=Obj(_checkpointer=saver))
        req = Obj(actor=2, agent="desk", thread="office", session="session", model="model",
                  manager=Obj(get_agent=lambda _: harness), _session=lambda: True,
                  _origin=time.perf_counter_ns())
        owner.arm(req)
        assert owner._history is None
        req.actor = 1
        owner.arm(req)
        assert isinstance(saver.codec.office_history, history.ReceiptPairHistory)
        result = asyncio.get_running_loop().create_future()
        if stop == "session":
            req._session = lambda: 1 / 0
        with owner.waiting(req, result, 4):
            if stop == "removed":
                path.unlink()
            elif stop == "changed":
                path.write_bytes(history.pilot_marker(_PILOT_SCOPE, expiry + 1))
            elif stop == "wall":
                owner._expires = 0
            elif stop == "elapsed":
                owner._deadline = 0
            elif stop == "timer":
                owner._end._callback()
        assert not result.done() and saver.codec.office_history is None
        path.write_bytes(history.pilot_marker(_PILOT_SCOPE, expiry))
        owner.arm(req)
        assert owner._history is None
        owner.close()
        result.cancel()

    asyncio.run(run())


@pytest.mark.parametrize("change", [
    "none", "missing_session", "disabled", "other_thread", "changed_model", "other_channel",
])
@pytest.mark.parametrize("mode", ["pilot", "registered"])
def test_pilot_only_selects_an_existing_dashboard_binding(tmp_path, monkeypatch, change, mode):
    import sqlite3
    import time
    from contextlib import closing

    home = tmp_path / "office-web"
    (home / ".mosswork").mkdir(parents=True)
    (home / "state").mkdir()
    (home / ".mosswork/office-lamp-binding.json").write_text('{"actor":"1","thread":"office"}')
    path = home / "state/office.db"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE agents(user_id, agent_id, default_model, enabled);
            CREATE TABLE threads(user_id, agent_id, thread_id, session_key, model_ref, channel_type);
            CREATE TABLE sessions(user_id, agent_id, thread_id, session_key, channel_type);
            INSERT INTO agents VALUES (1, 'desk', 'model', 1);
            INSERT INTO threads VALUES (1, 'desk', 'office', 'session', NULL, 'dashboard');
            INSERT INTO sessions VALUES (1, 'desk', 'office', 'session', 'dashboard');
        """)
        if change != "none":
            db.execute({
                "missing_session": "DELETE FROM sessions",
                "disabled": "UPDATE agents SET enabled=0",
                "other_thread": "UPDATE sessions SET thread_id='other'",
                "changed_model": "UPDATE threads SET model_ref='alt'",
                "other_channel": "UPDATE threads SET channel_type='api'",
            }[change])
            db.commit()
    before = path.read_bytes()
    deadline = int(time.time() + 300)
    marker = tmp_path / "flag"
    releases = tmp_path / "web-releases"
    if mode == "pilot":
        marker.write_bytes(history.pilot_marker(_PILOT_SCOPE, deadline))
        monkeypatch.setattr(history, "install_pilot", lambda *args: args[-1]._enabled())
        result = history.start_registered_pilot(releases, tmp_path, marker, deadline)
    else:
        binding = (home / ".mosswork/office-lamp-binding.json").read_bytes()
        marker.write_bytes(history.receipt_marker(_PILOT_SCOPE, binding))
        monkeypatch.setattr(history, "_install", lambda *args: args[-1]._enabled())
        result = history.start_registered_history(releases, tmp_path, marker)
    assert result is (change == "none")
    assert path.read_bytes() == before


@pytest.mark.parametrize("stop", ["disable", "rotate", "binding_missing", "corrupt", "pilot", "other_actor"])
def test_registration_stops_in_flight_and_cannot_restart_on_its_own(tmp_path, stop, sample):
    import asyncio
    import time
    from types import SimpleNamespace as Obj

    async def run():
        path, binding = tmp_path / "flag", tmp_path / "binding"
        raw = b'{"actor":"1","name":"private-name"}'
        binding.write_bytes(raw)
        data = history.receipt_marker(_PILOT_SCOPE, raw)
        assert all(value not in data for value in [b"desk", b"session", b"private-name"])
        path.write_bytes(data)
        owner = history.RegisteredHistory(_PILOT_SCOPE, path, binding, raw)
        assert not history.install_pilot(tmp_path, tmp_path, owner)
        saver = Obj(codec=Obj(), _office_history_sha=history.CHECKPOINT_SHA)
        harness = Obj(_checkpointer_instance=Obj(_checkpointer=saver))
        req = Obj(actor=2, agent="desk", thread="office", session="session", model="model",
                  manager=Obj(get_agent=lambda _: harness), _session=lambda: True,
                  _origin=time.perf_counter_ns())
        owner.arm(req)
        assert owner._history is None
        req.actor = 1
        owner.arm(req)
        current = saver.codec.office_history
        assert isinstance(current, history.ReceiptPairHistory)
        fetch(current, *sample)
        result = asyncio.get_running_loop().create_future()
        with owner.waiting(req, result, 4):
            assert current.prepare(idle)
            if stop == "disable":
                path.unlink()
            elif stop == "rotate":
                binding.write_bytes(raw.replace(b'1', b'2'))
            elif stop == "binding_missing":
                binding.unlink()
            elif stop == "corrupt":
                path.write_bytes(data + b" ")
            elif stop == "pilot":
                path.write_bytes(history.pilot_marker(_PILOT_SCOPE, int(time.time()) + 300))
            elif stop == "other_actor":
                path.write_bytes(history.receipt_marker((2, *_PILOT_SCOPE[1:]), raw))
        assert not result.done() and current._slot is None
        assert saver.codec.office_history is None and owner._scope is None
        path.write_bytes(data)
        binding.write_bytes(raw)
        owner.arm(req)
        assert owner._history is None
        fresh = history.RegisteredHistory(_PILOT_SCOPE, path, binding, raw)
        fresh.arm(req)
        assert fresh._history is not current and fresh._history._slot is None
        # The feature remains configured. The individual prefetch expires.
        fresh._timer._callback()
        assert saver.codec.office_history is None and fresh._enabled()
        fresh.arm(req)
        assert fresh._history._slot is None
        fresh.close()
        result.cancel()

    asyncio.run(run())


def test_registered_receipt_never_reuses_a_test_window(tmp_path):
    import time

    path, binding = tmp_path / "flag", tmp_path / "binding"
    raw = b'{}'
    binding.write_bytes(raw)
    deadline = int(time.time() + 600)
    path.write_bytes(history.pilot_marker(_PILOT_SCOPE, deadline))
    assert not history.RegisteredHistory(_PILOT_SCOPE, path, binding, raw)._enabled()
    path.write_bytes(history.receipt_marker(_PILOT_SCOPE, raw))
    assert not history.ReceiptPilot(_PILOT_SCOPE, path, deadline)._enabled()
    assert not history.RegisteredHistory(_PILOT_SCOPE, path, binding, b'[]')._enabled()


def test_registered_stage_pins_files_and_keeps_launcher_untouched(tmp_path, monkeypatch):
    import hashlib

    source = b'if True:\n                _context_os.environ["MOSSWORK_OFFICE_ASYNC_ACK"] = "1"\n'
    helper = b"# fixture"
    digest = hashlib.sha256(helper).hexdigest()
    with pytest.raises(ValueError, match="unverified office launcher"):
        history.build_history_launcher(source, digest)
    monkeypatch.setattr(history, "WEB_LAUNCHER_SHA", hashlib.sha256(source).hexdigest())
    raw = b'{"actor":"1","thread":"office","api_key":"private-value"}'
    monkeypatch.setattr(history, "_dashboard", lambda _: (_PILOT_SCOPE, None, raw))
    monkeypatch.setattr(history, "pilot_sources",
                        lambda _: {"fixture": (Path("source.py"), b"# fixture saver")})
    with pytest.raises(ValueError, match="invalid office history digest"):
        history.build_history_launcher(source, digest[:-1] + "'")
    with pytest.raises(ValueError, match="office history module changed"):
        history.stage_registered_history(tmp_path, source, helper + b" ", digest)
    old = tmp_path / "office-web.py"
    old.write_bytes(source)
    updated, flag = history.stage_registered_history(tmp_path, source, helper, digest)
    assert old.read_bytes() == source
    assert b"private-value" not in updated and b"private-value" not in flag.read_bytes()
    assert str(tmp_path).encode() not in updated
    assert flag.read_bytes() == history.receipt_marker(_PILOT_SCOPE, raw)
    assert (flag.parent / "modules/source.py").read_bytes() == b"# fixture saver"
    assert (flag.parent / "office_history_ready.py").read_bytes() == helper
    assert digest.encode() in updated
    with pytest.raises(FileExistsError):
        history.stage_registered_history(tmp_path, source, helper, digest)
    with pytest.raises(ValueError, match="unverified office launcher"):
        history.build_history_launcher(updated, digest)


@pytest.mark.parametrize("active", [
    False, True, "query", "scene", "open", "followup", "head", "count", "committed", "text", "read",
])
@pytest.mark.parametrize("case", ["valid", "stale_marker", "prior_changed", "reader_changed",
                                  "extra_anchor", "old_launcher", "bad_digest"])
def test_group_upgrade_keeps_previous_host_and_setting(tmp_path, monkeypatch, case, active):
    import hashlib

    def sha(v):
        return hashlib.sha256(v).hexdigest()

    old, helper, reader = b"original", b"candidate", b"reader"
    old_id, new_id = sha(old), sha(helper)
    pins = {
        False: "REGISTERED", True: "ACTIVE_GROUP", "query": "ACTIVE_QUERY",
        "scene": "ACTIVE_SCENE", "open": "ACTIVE_OPEN", "followup": "ACTIVE_FOLLOWUP",
        "head": "ACTIVE_HEAD", "count": "ACTIVE_COUNT", "committed": "ACTIVE_COMMITTED", "text": "ACTIVE_TEXT",
        "read": "ACTIVE_READ",
    }
    helper_pin = pins[active] + "_HELPER_SHA"
    monkeypatch.setattr(history, helper_pin, old_id)
    monkeypatch.setattr(history, "GROUP_READ_SHA", sha(reader))
    root = tmp_path.resolve()
    prior = root / ("office-history-" + old_id[:16])
    prior.mkdir()
    entry = prior / "office_history_ready.py"
    entry.write_bytes(b"changed" if case == "prior_changed" else old)
    flag = prior / "receipt-marker.txt"
    raw = b"private-registration"
    registered = history.receipt_marker(_PILOT_SCOPE, raw)
    flag.write_bytes(b"stale" if case == "stale_marker" else registered)
    before = (entry.read_bytes(), flag.read_bytes())
    read = root / history.GROUP_HOST / "infra/agents/dashboard_read.py"
    read.parent.mkdir(parents=True)
    read.write_bytes(b"changed" if case == "reader_changed" else reader)
    source = (
        'host = "office-projected-read-r2282"\n'
        f'pins = "{history.RECEIPT_SHA} {history.REGISTERED_READ_SHA}"\n'
        f'path = "office-history-{old_id[:16]}"\n'
        f'helper = "{old_id}"\n'
        'start(releases, _pair_dir / "modules", _pair_flag)\n'
    ).encode()
    if active:
        source = (source.replace(b"office-projected-read-r2282", history.GROUP_HOST.encode())
                  .replace(history.RECEIPT_SHA.encode(), history.GROUP_RECEIPT_SHA.encode())
                  .replace(history.REGISTERED_READ_SHA.encode(), history.GROUP_READ_SHA.encode())
                  .replace(b"_pair_flag)", b"_pair_flag, group=True)"))
    if case == "extra_anchor":
        source += b"# " + (old_id.encode() if active else b"office-projected-read-r2282") + b"\n"
    if case != "old_launcher":
        launcher_pin = pins[active] + "_LAUNCHER_SHA"
        monkeypatch.setattr(history, launcher_pin, sha(source))
    monkeypatch.setattr(history, "_dashboard", lambda _: (_PILOT_SCOPE, None, raw))

    def sources(releases, *, group):
        assert releases == root and group is True
        return {"handler": (Path("receipt.py"), b"fixture")}

    monkeypatch.setattr(history, "pilot_sources", sources)
    new_root = root / ("office-history-" + new_id[:16])
    if case == "valid":
        changed, marker = history.stage_registered_history(root, source, helper, new_id, group=True)
        assert marker == new_root / "receipt-marker.txt" and marker.read_bytes() == registered
        assert (new_root / "modules/receipt.py").read_bytes() == b"fixture"
        for term in [history.GROUP_HOST, history.GROUP_READ_SHA, history.GROUP_RECEIPT_SHA, new_id, "group=True"]:
            assert term.encode() in changed
        assert old_id.encode() not in changed and raw not in changed
    else:
        with pytest.raises(ValueError):
            history.stage_registered_history(root, source, helper,
                                             old_id if case == "bad_digest" else new_id, group=True)
        assert not new_root.exists()
    assert (entry.read_bytes(), flag.read_bytes()) == before


def test_group_pin_does_not_enable_the_previous_module(monkeypatch):
    import hashlib

    body = (b"async def fake():\n        self.used = False\n        if True:\n"
            b"                    await asyncio.wait((result,), timeout=_RECEIPT_QUEUE_SECONDS)\n"
            b'        self._mark("history")\n')
    monkeypatch.setattr(history, "GROUP_RECEIPT_SHA", hashlib.sha256(body).hexdigest())
    with pytest.raises(ValueError, match="unverified"):
        history.build_receipt_overlay(body)
    assert b"self._history_owner.waiting" in history.build_receipt_overlay(body, group=True)
    with pytest.raises(ValueError, match="unverified"):
        history.build_receipt_overlay(body + b"\n", group=True)

@pytest.mark.parametrize("outcome", ["ok", "false", "cancelled", "exception", "reload", "shutdown"])
def test_next_load_runs_only_after_verified_delivery(monkeypatch, outcome):
    import asyncio
    import os
    from types import ModuleType, SimpleNamespace
    from unittest.mock import Mock

    path = os.environ.get("LDM_OFFICE_GROUP_RECEIPT_SOURCE")
    if not path:
        pytest.skip("requires pinned group-capable office source")
    rc = ModuleType("verified_delivery")
    exec(history.build_query_overlay(Path(path).read_bytes()), rc.__dict__)

    async def run():
        result = asyncio.get_running_loop().create_future()
        if outcome == "cancelled":
            result.cancel()
        elif outcome == "exception":
            result.set_exception(ValueError("unknown result"))
        else:
            result.set_result(outcome != "false")
        completed = []

        async def deliver(self, *args):
            assert not seen.called
            self._delta_delivered = outcome != "reload"
            completed.append(True)

        monkeypatch.setattr(rc._OriginalPowerReceipt, "_complete", deliver)
        seen = Mock(side_effect=RuntimeError("closed") if outcome == "shutdown" else None)
        item = object.__new__(rc.DashboardPowerReceipt)
        item._history_owner = SimpleNamespace(after_delivery=seen)
        await item._complete("desk", True, result, "key")
        assert completed == [True]
        if outcome in ("ok", "shutdown"):
            seen.assert_called_once_with(item)
        else:
            seen.assert_not_called()

    asyncio.run(run())


@pytest.mark.parametrize("support,verified", [(True, True), (True, False), (False, True)])
@pytest.mark.parametrize("scene", [None, ("下班离场", 15)])
def test_power_query_only_releases_session_by_mutual_opt_in(support, verified, scene):
    import asyncio
    import os
    from contextlib import asynccontextmanager
    from types import ModuleType
    from types import SimpleNamespace as Obj
    from unittest.mock import Mock

    path = os.environ.get("LDM_OFFICE_GROUP_RECEIPT_SOURCE")
    if not path:
        pytest.skip("requires pinned group-capable office source")
    rc = ModuleType("concurrent_receipt")
    source = Path(path).read_bytes()
    with pytest.raises(ValueError, match="unverified"):
        history.build_query_overlay(source + b"# changed")
    exec(history.build_query_overlay(source), rc.__dict__)

    async def exercise():
        seen = []
        channel = Obj(channel_type="dashboard", get_debounce_key=lambda _: "key")
        result = asyncio.get_running_loop().create_future()

        async def session(_, key, action):
            seen.append(("session", result.done()))
            return await action()

        @asynccontextmanager
        async def locked(*_):
            seen.append(("graph", result.done()))
            yield

        async def deliver(self, text):
            if scene and support:
                assert "下班离场" in text
                assert ("15/15" in text) is verified
                assert ("仍待核对" in text) is not verified
                assert ("office_scene" in self._group_metadata) is verified
                seen.append(("delivered", "已完成" in text))
            else:
                seen.append(("delivered", "已核实" in text))

        owner = Obj(user_id=1, agent_id="agent", thread_id="room", session_key="key", channel_type="dashboard")
        gateway = Obj(channel_manager=Obj(get_channel=lambda _: channel, run_in_session=session),
                      dashboard_channel_id="dash", require_session=lambda *_: owner, notify_dashboard_push=Mock())
        manager = Obj(_thread_execution_lock=locked)
        item = rc.DashboardPowerReceipt(manager, gateway, 1, "agent", "room", "key", "home", "request")
        rc._OriginalPowerReceipt._deliver = deliver
        assert item.offer.supports_scene_query is True
        for invalid in (("bad\\nname", 1), ("name", True), (1,), ("name", 0), ("name", 129)):
            assert not item.offer("request", "筒灯", True, result, allow_queries=True, scene=invalid)
        assert not item.offer("request", "筒灯", True, result, scene=("离场", 1))
        assert item.offer.supports_power_query is True
        assert not item.offer("other", "筒灯", True, result, allow_queries=True)
        assert item.offer("request", "筒灯", True, result, **({"allow_queries": True, "scene": scene} if support else {}))
        assert not item.offer("request", "筒灯", True, result, allow_queries=not support)
        await asyncio.sleep(0)
        assert seen == ([] if support else [("session", False)])
        result.set_result(verified)
        await asyncio.wait_for(asyncio.gather(*rc._deliveries), 2)
        assert seen == [("session", support), ("graph", True), ("delivered", verified)]

    asyncio.run(exercise())


@pytest.mark.parametrize("case", [
    "ready", "fast", "changed", "revoked", "invalidated", "released", "broken", "cancelled", "late",
    "marker_late", "binding_late", "next_before", "next_during",
])
def test_interactive_receipt_preparation_never_reserves_a_session(case, tmp_path, sample):
    import asyncio
    import os
    import time
    from types import ModuleType
    from types import SimpleNamespace as Obj

    path = os.environ.get("LDM_OFFICE_GROUP_RECEIPT_SOURCE")
    if not path:
        pytest.skip("requires pinned group-capable office source")
    rc = ModuleType("interactive_history")
    exec(history.build_query_overlay(Path(path).read_bytes()), rc.__dict__)
    binding = tmp_path / "binding"
    marker = tmp_path / "opt-in"
    binding.write_bytes(b"current")
    marker.write_bytes(history.receipt_marker(_PILOT_SCOPE, binding.read_bytes()))

    async def exercise():
        loop = asyncio.get_running_loop()
        result = loop.create_future()
        saver = Obj(codec=Obj(), _office_history_sha=history.CHECKPOINT_SHA)
        harness = Obj(_checkpointer_instance=Obj(_checkpointer=saver))
        owner = history.RegisteredHistory(_PILOT_SCOPE, marker, binding, binding.read_bytes())
        manager = Obj(get_agent=lambda _: harness, office_receipt_history=owner)
        auth = Obj(user_id=1, agent_id="desk", thread_id="office", session_key="session", channel_type="dashboard")
        gateway = Obj(require_session=lambda *_: auth)
        receipt = rc.DashboardPowerReceipt(manager, gateway, *_PILOT_SCOPE, "request")
        receipt._origin = time.perf_counter_ns() - (5_000_000_000 if case == "late" else 0)
        h = saver.codec.office_history
        if case == "broken":
            def failed(*_):
                raise RuntimeError("preparation failed")
            owner.waiting = failed
        task = asyncio.create_task(receipt._open_wait(result))
        try:
            # The ACK read may commit after the wait has already started.
            await asyncio.sleep(0)
            fetch(h, *sample)
            if case in ("next_before", "next_during"):
                started = Event()
                dropped = Event()

                def hold(base, raw, available):
                    import time
                    started.set()
                    end = time.monotonic() + 2
                    while time.monotonic() < end:
                        if not available():
                            dropped.set()
                            raise InterruptedError
                        time.sleep(.002)
                    raise AssertionError("background decode did not yield")

                h._prepare = hold
                if case == "next_during":
                    assert await asyncio.to_thread(started.wait, 2)
                rc.DashboardPowerReceipt(manager, gateway, *_PILOT_SCOPE, "followup")
                if case == "next_during":
                    assert await asyncio.to_thread(dropped.wait, 2)
                    assert not task.done()
            if case == "fast":
                result.set_result(True)
            elif case == "revoked":
                marker.unlink()
            elif case == "released":
                auth = None
            if case == "cancelled":
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert not result.done() and not h.submissions
                return
            prepared = case in ("ready", "changed", "invalidated", "marker_late", "binding_late")
            if prepared:
                # Observe the actual completion of the background work.
                async def ready():
                    while h._slot is None or h._slot[3] is None:
                        await asyncio.sleep(.005)
                await asyncio.wait_for(ready(), timeout=2)
                if case == "invalidated":
                    binding.write_bytes(b"changed")
                elif case in ("marker_late", "binding_late"):
                    (marker if case == "marker_late" else binding).write_bytes(b"changed")
                    assert await asyncio.to_thread(fetch, h, *sample) == sample[0].loads_typed(sample[1])
                    assert not h.hits
                elif case == "changed":
                    serializer, data = sample
                    new = serializer.loads_typed(data)
                    new["channel_values"]["messages"].value[-1].content = "new query"
                    current = serializer.dumps_typed(new)
                    assert fetch(h, serializer, current) == new
                else:
                    # A real query can consume the first copy during the wait.
                    assert fetch(h, *sample) == sample[0].loads_typed(sample[1])
            elif case != "fast":
                await asyncio.sleep(.45)
            if not result.done():
                assert not task.done()
                result.set_result(False)
            await asyncio.wait_for(task, timeout=1)
            assert result.result() is (case == "fast")
            assert fetch(h, *sample) == sample[0].loads_typed(sample[1])
            assert h.submissions == int(prepared or case == "next_during")
            assert h.hits == (2 if case == "ready" else 0)
        finally:
            owner.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("case", [
    "ready", "already_active", "held", "no_read", "no_lock", "revoked", "different_session",
    "cancelled", "changed", "third_turn", "expired", "disconnected", "quick_result", "detached",
    "replaced_lock", "replaced_history",
])
def test_prepare_once_after_an_interactive_query(case, tmp_path, sample):
    import asyncio
    import os
    import time
    from types import ModuleType
    from types import SimpleNamespace as Obj

    path = os.environ.get("LDM_OFFICE_GROUP_RECEIPT_SOURCE")
    if not path:
        pytest.skip("requires pinned group-capable office source")
    rc = ModuleType("interactive_query_history")
    exec(history.build_query_overlay(Path(path).read_bytes()), rc.__dict__)
    marker = tmp_path / "on"
    binding = tmp_path / "binding"
    binding.write_bytes(b"fixture")
    marker.write_bytes(history.receipt_marker(_PILOT_SCOPE, binding.read_bytes()))

    async def exercise():
        loop = asyncio.get_running_loop()
        result = loop.create_future()
        saver = Obj(codec=Obj(), _office_history_sha=history.CHECKPOINT_SHA)
        harness = Obj(_checkpointer_instance=Obj(_checkpointer=saver))
        owner = history.RegisteredHistory(_PILOT_SCOPE, marker, binding, binding.read_bytes())
        lock = asyncio.Lock()
        locks = {("desk", "office"): lock} if case != "no_lock" else {}
        manager = Obj(get_agent=lambda _: harness, office_receipt_history=owner, _thread_execution_locks=locks)
        auth = Obj(user_id=1, agent_id="desk", thread_id="office", session_key="session", channel_type="dashboard")
        gateway = Obj(require_session=lambda *_: auth)
        receipt = rc.DashboardPowerReceipt(manager, gateway, *_PILOT_SCOPE, "request")
        receipt._allow_queries = True
        receipt._origin = time.perf_counter_ns() - (5_000_000_000 if case == "expired" else 0)
        h = saver.codec.office_history
        serializer, data = sample
        current = serializer.loads_typed(data)
        current["channel_values"]["messages"].value[-1].content = "query"
        new = serializer.dumps_typed(current)
        task = asyncio.create_task(receipt._open_wait(result))

        async def prepared():
            while not (h._slot and h._slot[3] is not None):
                await asyncio.sleep(.01)

        try:
            fetch(h, *sample)
            if case == "replaced_history":
                owner._detach()
            elif case == "expired":
                await asyncio.sleep(.3)
                assert h.wake_receipt is None and not task.done()
            elif case != "already_active":
                async with asyncio.timeout(1):
                    while h.wake_receipt is None:
                        await asyncio.sleep(.005)
            async with lock:
                scope = _PILOT_SCOPE
                if case == "different_session":
                    scope = (*scope[:3], "other", scope[-1])
                rc.DashboardPowerReceipt(manager, gateway, *scope, "query")
                if case == "replaced_history":
                    h = saver.codec.office_history
                if case == "replaced_lock":
                    locks["desk", "office"] = asyncio.Lock()
                if case != "no_read":
                    assert fetch(h, serializer, new) == current
                if case == "held":
                    await asyncio.sleep(.42)
                    assert not h.submissions and not task.done()
                    result.set_result(True)
                elif case == "cancelled":
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                    assert not result.done() and not h.submissions
                    return
                elif case == "revoked":
                    marker.unlink()
                elif case == "disconnected":
                    auth = None
                elif case == "detached":
                    owner.close()
                elif case == "quick_result":
                    result.set_result(False)
            if case in ("ready", "already_active", "changed", "third_turn"):
                await asyncio.wait_for(prepared(), 2)
                assert not lock.locked() and not task.done() and h.submissions == 1
                if case == "third_turn":
                    async with lock:
                        rc.DashboardPowerReceipt(manager, gateway, *scope, "later")
                        fetch(h, *sample)
                    await asyncio.sleep(.4)
                    assert h.submissions == 1 and h.hits == 0
            else:
                await asyncio.sleep(.47)
                assert not h.submissions
            if not result.done():
                result.set_result(True)
            await asyncio.wait_for(task, 1)
            assert not lock.locked()
            if case in ("ready", "already_active"):
                a, b = fetch(h, serializer, new), fetch(h, serializer, new)
                assert a == b == current and a is not b and h.hits == 2
            elif case == "changed":
                assert fetch(h, *sample) == serializer.loads_typed(data)
                assert not h.hits
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            owner.close()

    asyncio.run(exercise())
