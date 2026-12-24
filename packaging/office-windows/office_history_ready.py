"""Optional preparation of an office message snapshot.

Only for the dedicated, registered office conversation. The owner may prepare
a previously read or committed snapshot during verification or after delivery.
The owner must clear on idle expiry, unbinding and shutdown.
The saver still reads the current row and validates external fields on every
request. No message reducer, final history, hardware reading or action is cached.
"""

import asyncio
import hashlib
import json
import time
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Lock, local

CHECKPOINT_SHA = "ea34180585fd40c09427a24476836b635fc818b79e4e2d7afa97f2686f9ece3d"
MIN_BYTES = 256 * 1024
MAX_BYTES = 2 * 1024 * 1024
MAX_AGE = 60.0
PREPARE_DELAY = 0.05
PAIR_DELAY = 0.125
PAIR_AFTER_ACK = 0.325
PREPARE_SLICE = 0.002
SERDE_SHA = "daad0d87adccf5a2b135e9c10b2e85ac200dd5576a3b729a03caf90b727215c8"


def _plain_messages(raw, idle):
    """Inspect tags without importing constructors or running message hooks."""
    import ormsgpack
    from langgraph.checkpoint.serde import jsonplus as jp

    message, snapshot = object(), object()
    count = 0

    def check(tag, data):
        nonlocal count
        if not idle():
            raise InterruptedError
        if tag == jp.EXT_DELTA_SNAPSHOT:
            count += 1
            rows = ormsgpack.unpackb(data, ext_hook=check)
            if type(rows) is list and rows and all(row is message for row in rows):
                return snapshot
        elif tag == jp.EXT_PYDANTIC_V2:
            parts = ormsgpack.unpackb(data)
            if (
                type(parts) is list
                and len(parts) == 4
                and parts[:2]
                in (
                    ["langchain_core.messages.human", "HumanMessage"],
                    ["langchain_core.messages.ai", "AIMessage"],
                )
                and type(parts[2]) is dict
                and parts[3] == "model_validate_json"
            ):
                return message
        raise ValueError("unsupported snapshot extension")

    doc = ormsgpack.unpackb(raw, ext_hook=check)
    channels = doc["channel_values"]
    return count == 1 and channels["messages"] is snapshot and "files" not in channels


def _idle_decode(base, raw, idle):
    """Interrupt the pinned snapshot loader between messages.

    The original serializer recursively unpacks one large extension in one
    call. Handle only the verified container here. Every message still goes
    through the original hook with its permission checks and constructor.
    Never change a hook shared with a foreground read.
    """
    import ormsgpack
    from langgraph.checkpoint.serde import jsonplus as jp

    if hashlib.sha256(Path(jp.__file__).read_bytes()).hexdigest() != SERDE_SHA:
        raise ValueError("unverified serializer")
    hook = base._unpack_ext_hook

    def message(tag, data):
        if not idle():
            raise InterruptedError
        if tag != jp.EXT_PYDANTIC_V2:
            raise ValueError("unexpected message")
        return hook(tag, data)

    def snapshot(tag, data):
        if tag != jp.EXT_DELTA_SNAPSHOT:
            raise ValueError("unexpected extension")
        values = ormsgpack.unpackb(data, ext_hook=message, option=ormsgpack.OPT_NON_STR_KEYS)
        return jp._DeltaSnapshot(values)

    return ormsgpack.unpackb(raw, ext_hook=snapshot, option=ormsgpack.OPT_NON_STR_KEYS)


def _policy(base):
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    if type(base) is not JsonPlusSerializer or base.pickle_fallback or base._custom_unpack_ext_hook:
        return None
    allowed = base._allowed_msgpack_modules
    return base, base._unpack_ext_hook, frozenset(allowed) if isinstance(allowed, set) else allowed


@dataclass
class _Read:
    generation: int
    ready: tuple | None
    pending: tuple | None = None


class IdleHistory:
    """Scope a single slot to a successful read of one thread's root message channel."""

    _allow_files_walk = False

    def __init__(self, thread, *, clock=time.monotonic):
        if type(thread) is not str or not thread.strip():
            raise ValueError("missing office thread")
        self._thread = thread
        self._clock = clock
        self._lock = Lock()
        self._scope = local()
        self._generation = 0
        self._busy = False
        self._slot = None
        self.hits = 0
        self.submissions = 0

    def clear(self):
        with self._lock:
            self._generation += 1
            self._slot = None

    @contextmanager
    def reading(self, config, channels):
        previous = getattr(self._scope, "state", None)
        self._scope.state = None
        try:
            key = config.get("configurable") or {}
            if (
                key.get("thread_id") != self._thread
                or key.get("checkpoint_ns", "") != ""
                or not (
                    channels in (["messages"], ("messages",))
                    or (self._allow_files_walk and type(channels) in (list, tuple)
                        and tuple(channels) in (("messages", "files"), ("files", "messages")))
                )
            ):
                yield
                return
            with self._lock:
                self._generation += 1
                generation = self._generation
                ready, self._slot = self._slot, None
            state = self._scope.state = _Read(generation, ready)
            yield
            if state.pending is not None:
                with self._lock:
                    if self._generation == generation:
                        self._slot = state.pending
        finally:
            self._scope.state = previous

    def _prepare(self, base, raw, available):
        return _idle_decode(base, raw, available)

    def _take(self, slot):
        policy, raw, deadline, value = slot
        return value, (policy, raw, deadline, None)

    def decode(self, base, data):
        """Called on the inner checkpoint only, after normal blob validation."""
        state = getattr(self._scope, "state", None)
        kind, raw = data
        if (
            state is None
            # SQLite walks newest first. An older ancestor may still be
            # needed for files, but cannot replace this read's message seed.
            or state.pending is not None
            or kind != "msgpack"
            or type(raw) is not bytes
            or not MIN_BYTES <= len(raw) <= MAX_BYTES
        ):
            return base.loads_typed(data)
        policy = _policy(base)
        if policy is None:
            return base.loads_typed(data)
        ready = state.ready
        if ready is not None:
            old_policy, old_raw, deadline, result = ready
            if (
                result is not None
                and old_policy[0] is base
                and old_policy == policy
                and self._clock() < deadline
                and raw == old_raw
            ):
                with self._lock:
                    current = self._generation == state.generation
                if not current:
                    return base.loads_typed(data)
                try:
                    restored, next_slot = self._take(ready)
                except Exception:
                    state.ready = None
                else:
                    with self._lock:
                        if (self._generation == state.generation and self._clock() < deadline
                                and _policy(base) == policy):
                            state.ready = None
                            state.pending = next_slot
                            self.hits += 1
                            return restored
        result = base.loads_typed(data)
        from langgraph.checkpoint.serde.jsonplus import _DeltaSnapshot

        channels = result.get("channel_values") if type(result) is dict else None
        if type(channels) is dict and type(channels.get("messages")) is _DeltaSnapshot:
            state.pending = policy, raw, self._clock() + MAX_AGE, None
        return result

    def prepare(self, idle, expected_generation=None):
        return self._prepare_slot(idle, expected_generation, self._prepare)

    def _prepare_slot(self, idle, expected_generation, decode):
        """Do optional work outside the lock. A new read always takes priority."""
        with self._lock:
            if expected_generation is not None and self._generation != expected_generation:
                return False
            if self._busy or self._slot is None or self._slot[3] is not None:
                return False
            (policy, raw, deadline, _), self._slot = self._slot, None
            generation = self._generation
            self._busy = True
        try:
            base = policy[0]
            # The native unpacker can call thousands of Python constructors
            # without a scheduler handoff. Yield only in speculative work, while
            # no history lock is held. Recheck cancellation after each yield.
            resume = time.monotonic() + PREPARE_SLICE

            def available():
                nonlocal resume
                if time.monotonic() >= resume:
                    time.sleep(0.001)
                    resume = time.monotonic() + PREPARE_SLICE
                return idle() and generation == self._generation and self._clock() < deadline

            if not available() or not _plain_messages(raw, available):
                return False
            if _policy(base) != policy or not idle():
                return False
            with self._lock:
                if generation != self._generation:
                    return False
            result = decode(base, raw, available)
            if not idle() or self._clock() >= deadline or _policy(base) != policy:
                return False
            with self._lock:
                if generation != self._generation:
                    return False
                self._slot = policy, raw, deadline, result
                return True
        except Exception:
            # Only speculative work is optional. Real read errors propagate.
            return False
        finally:
            with self._lock:
                self._busy = False


def _pack_messages(snapshot, available):
    """Only called on the result of the original, policy-checked decoder."""
    import ormsgpack
    from langchain_core.messages import AIMessage, HumanMessage

    if type(snapshot.value) is not list or not 0 < len(snapshot.value) <= 4096:
        raise ValueError("unexpected snapshot size")
    rows = []
    for message in snapshot.value:
        if not available():
            raise InterruptedError
        if type(message) not in (HumanMessage, AIMessage) or message.__pydantic_private__ is not None:
            raise ValueError("unsupported message state")
        rows.append([
            int(type(message) is AIMessage), message.__dict__, message.__pydantic_extra__,
            list(message.__pydantic_fields_set__),
        ])
    packed = ormsgpack.packb(rows)
    if len(packed) > MAX_BYTES:
        raise ValueError("oversize message state")
    return packed


def _unpack_messages(raw, packed, available=None):
    """Rebuild fresh objects from private, in-memory state for these identical bytes."""
    import ormsgpack
    from langchain_core.messages import AIMessage, HumanMessage
    from langgraph.checkpoint.serde import jsonplus as jp

    def snapshot(tag, _):
        if tag != jp.EXT_DELTA_SNAPSHOT:
            raise ValueError("unexpected extension")
        messages = []
        for kind, fields, extra, keys in ormsgpack.unpackb(packed):
            if available is not None and not available():
                raise InterruptedError
            obj = object.__new__((HumanMessage, AIMessage)[kind])
            obj.__setstate__({
                "__dict__": fields, "__pydantic_extra__": extra,
                "__pydantic_fields_set__": set(keys), "__pydantic_private__": None,
            })
            messages.append(obj)
        return jp._DeltaSnapshot(messages)

    return ormsgpack.unpackb(raw, ext_hook=snapshot, option=ormsgpack.OPT_NON_STR_KEYS)


class PackedHistory(IdleHistory):
    """After the ACK, prepare immutable state for repeated identical seeds.

    All packaging work runs in prepare(), never in a foreground cache miss.
    The caller must schedule it only while waiting for device verification.
    Each hit gets new message objects. A hit does not extend the deadline.
    """

    _foreground = None
    followup = wake_receipt = None
    _start_after = PREPARE_DELAY
    _after_ack = 0.0

    @contextmanager
    def during_readback(self, thread, result, *, timeout, accepted_ns=None):
        """Run optional work inside the existing owner session's ACK wait.

        Entry is after a committed dashboard turn and authenticated positive
        ACK. Nothing here reads the DB, joins the worker, dispatches a command,
        changes the receipt deadline or consumes the gateway result.
        """
        loop = asyncio.get_running_loop()
        if (thread != self._thread or not isinstance(result, asyncio.Future)
                or result.get_loop() is not loop or result.done() or timeout <= self._start_after):
            yield
            return
        now = time.perf_counter()
        earliest = now + self._start_after
        if self._after_ack and accepted_ns is not None:
            if type(accepted_ns) is not int or not 0 < accepted_ns <= time.perf_counter_ns():
                yield
                return
            # The ACK turn may already have spent time saving history. The
            # session reservation and the service ACK have different origins.
            earliest = max(earliest, accepted_ns / 1_000_000_000 + self._after_ack)
        delay = max(self._start_after, earliest - now)
        if delay >= timeout:
            yield
            return
        with self._lock:
            eligible = self._slot is not None and self._slot[3] is None and not self._busy
            generation = self._generation
        if not eligible:
            yield
            return
        stop = Event()
        foreground = self._foreground
        deadline = self._clock() + timeout

        def finish(_):
            stop.set()

        def available():
            return not stop.is_set() and self._foreground is foreground and self._clock() < deadline

        def submit():
            nonlocal timer
            if result.done() or not available():
                return
            # A coarse event-loop clock can dispatch a timer early on Windows.
            # Re-arm only the optional work, never sleep in the result path.
            remaining = earliest - time.perf_counter()
            if remaining > 0:
                timer = loop.call_later(max(remaining, time.get_clock_info("monotonic").resolution), submit)
                return
            # A newer checkpoint read can invalidate the captured slot even
            # without a follow-up on this session. Skip queuing a known miss.
            with self._lock:
                if self._generation != generation:
                    return
            try:
                loop.run_in_executor(None, self.prepare, available, generation)
                self.submissions += 1
            except RuntimeError:
                # Shutdown can race the reservation. The actual receipt still runs.
                stop.set()

        # If the device is already responding, leave the event loop and workers
        # alone. Never delay the actual wait or extend the session reservation.
        timer = loop.call_later(delay, submit)
        result.add_done_callback(finish)
        try:
            yield
        finally:
            stop.set()
            timer.cancel()
            result.remove_done_callback(finish)

    def _prepare(self, base, raw, available):
        result = _idle_decode(base, raw, available)
        return _pack_messages(result["channel_values"]["messages"], available)

    def _take(self, slot):
        _, raw, _, packed = slot
        return _unpack_messages(raw, packed), slot


class ReceiptPairHistory(PackedHistory):
    """Prepare two independent, single-use decodes while awaiting verification.

    Both the transcript check and the subsequent graph update reconstruct the
    delta seed. Only that seed is prepared. Each call still reads the current
    checkpoint and writes, and revalidates the bytes, policy and deadline.
    """

    # Allow the 250 ms check and its response to finish, while retaining a
    # minimum quiet interval after the session lock. Only preparation waits.
    # The full graph asks the saver for both channels in one walk. Keep
    # the original query, file seeds and every delta write on the live path.
    _allow_files_walk = True
    _start_after = PAIR_DELAY
    _after_ack = PAIR_AFTER_ACK
    use_when = None

    def prepare_next(self, idle, generation):
        # The next graph load needs only one seed. No extra pack/unpack and
        # no second copy that could outlive this next live read.
        def one(base, raw, available):
            return (_idle_decode(base, raw, available),)

        return self._prepare_slot(idle, generation, one)

    @contextmanager
    def reading_head(self, config):
        """Scope the latest root read, consuming a slot only for a large seed.

        A normal delta head is small. Its separate get_delta_channel_history
        still owns the slot. No seek, historical read or child graph may take it.
        """
        key = config.get("configurable") or {}
        prior = getattr(self._scope, "head", None)
        self._scope.head = None
        try:
            with ExitStack() as stack:
                if (key.get("thread_id") == self._thread and key.get("checkpoint_ns", "") == ""
                        and not key.get("checkpoint_id") and not key.get("thread_ts")):
                    self._scope.head = (stack, config)
                yield
        finally:
            self._scope.head = prior

    def decode(self, base, data):
        head = getattr(self._scope, "head", None)
        if (head is not None and getattr(self._scope, "state", None) is None
                and data[0] == "msgpack" and type(data[1]) is bytes and MIN_BYTES <= len(data[1]) <= MAX_BYTES):
            stack, config = head
            stack.enter_context(self.reading(config, ["messages"]))
        return super().decode(base, data)

    def remember_head(self, config, checkpoint, base, data, generation):
        """Offer the committed seed bytes, never the writer's mutable messages."""
        from langgraph.checkpoint.serde.jsonplus import _DeltaSnapshot

        cfg = config["configurable"]
        if (cfg.get("thread_id") != self._thread or cfg.get("checkpoint_ns", "") != ""
                or type(checkpoint["channel_values"].get("messages")) is not _DeltaSnapshot):
            return
        kind, _, raw = data
        if kind != "msgpack" or type(raw) is not bytes or not MIN_BYTES <= len(raw) <= MAX_BYTES:
            return
        policy = _policy(base)
        if policy is None:
            return
        with self._lock:
            if self._generation == generation:
                self._generation += 1
                self._slot = policy, raw, self._clock() + MAX_AGE, None

    def _prepare(self, base, raw, available):
        first = _idle_decode(base, raw, available)
        packed = _pack_messages(first["channel_values"]["messages"], available)
        if not available():
            raise InterruptedError
        second = _unpack_messages(raw, packed, available)
        return first, second

    def _take(self, slot):
        # An interactive query may use a matching copy before the receipt
        # wait ends. Check the local opt-in on the reading worker as well.
        if self.use_when is not None and not self.use_when():
            raise ValueError("office history setting changed")
        policy, raw, deadline, copies = slot
        return copies[0], (policy, raw, deadline, copies[1:] or None)


def build_checkpoint_overlay(source: bytes) -> bytes:
    """Build a disabled-by-default copy for the pinned office web runtime."""
    text = source.decode("utf-8").replace("\r\n", "\n")
    if hashlib.sha256(text.encode()).hexdigest() != CHECKPOINT_SHA:
        raise ValueError("unverified office checkpoint module")
    original = "        checkpoint = self.base.loads_typed((inner_kind, payload))"
    hook = """        history = getattr(self, "office_history", None)
        if history is None:
            checkpoint = self.base.loads_typed((inner_kind, payload))
        else:
            checkpoint = history.decode(self.base, (inner_kind, payload))"""
    entry = "    def setup(self) -> None:"
    reader = "    _office_history_sha = " + repr(CHECKPOINT_SHA) + "\n\n" + """    def get_delta_channel_history(self, *, config, channels):
        history = getattr(self.codec, "office_history", None)
        if history is None:
            return super().get_delta_channel_history(config=config, channels=channels)
        with history.reading(config, channels):
            return super().get_delta_channel_history(config=config, channels=channels)

"""
    if text.count(original) != 1 or text.count(entry) != 1:
        raise ValueError("unexpected saver layout")
    head = """    def get_tuple(self, config):
        history = getattr(self.codec, "office_history", None)
        if not hasattr(history, "reading_head"):
            return super().get_tuple(config)
        with history.reading_head(config):
            return super().get_tuple(config)

"""
    begin = "        if self.compact:"
    start = """        history = getattr(self.codec, "office_history", None)
        generation = getattr(history, "_generation", None)
"""
    end = '        return {"configurable": {"thread_id": cfg["thread_id"]'
    committed = f"""        if (kind == FORMAT and len(value) >= {MIN_BYTES} and hasattr(history, "remember_head")
                and getattr(self.codec, "office_history", None) is history):
            try:
                history.remember_head(config, checkpoint, self.codec.base, unpack_envelope(value), generation)
            except Exception:
                pass  # Optional preparation cannot change a committed write's result.
"""
    if text.count(begin) != 1 or text.count(end) != 1:
        raise ValueError("unexpected checkpoint writer layout")
    text = text.replace(begin, start + begin).replace(end, committed + end)
    text = text.replace(original, hook).replace(entry, head + reader + entry)
    compile(text, "<office-checkpoint>", "exec")
    return text.encode()


RECEIPT_SHA = "573764914adf412ba907d304cfda3d634ed77e01a3fd78aa43c3a191a180fc95"


class ReceiptHistory:
    """Opt in one existing, authenticated dashboard binding on its original loop.

    Never create the agent, the connection or the binding here. The owner
    calls close() on cancellation, revocation or shutdown. A timer detaches
    the single slot even when the employee does not send another message.
    """

    def __init__(self, actor, agent, thread, session, model, *, prepare_pair=False):
        if type(prepare_pair) is not bool:
            raise ValueError("invalid receipt preparation mode")
        self._factory = ReceiptPairHistory if prepare_pair else PackedHistory
        if type(actor) is not int or actor <= 0 or not all(
            type(v) is str and v.strip() for v in (agent, thread, session, model)
        ):
            raise ValueError("missing receipt scope")
        self._scope = actor, agent, thread, session, model
        self._timer = self._codec = self._history = None

    def _detach(self):
        if self._timer is not None:
            self._timer.cancel()
        if self._history is not None:
            self._history.clear()
            if getattr(self._codec, "office_history", None) is self._history:
                self._codec.office_history = None
        self._timer = self._codec = self._history = None

    def close(self):
        self._scope = None
        self._detach()

    def matches(self, receipt):
        return type(receipt.actor) is int and self._scope == (
            receipt.actor, receipt.agent, receipt.thread, receipt.session, receipt.model
        )

    def arm(self, receipt):
        if not self.matches(receipt):
            return
        loop = asyncio.get_running_loop()
        harness = receipt.manager.get_agent(receipt.agent)
        saver = getattr(getattr(harness, "_checkpointer_instance", None), "_checkpointer", None)
        if getattr(saver, "_office_history_sha", None) != CHECKPOINT_SHA:
            return
        codec = saver.codec
        if codec is self._codec or getattr(codec, "office_history", None) is not None:
            return
        self._detach()
        self._history = self._factory(receipt.thread)
        self._timer = loop.call_later(MAX_AGE, self._detach)
        self._codec = codec
        codec.office_history = self._history

    def waiting(self, receipt, result, timeout):
        if (self.matches(receipt) and self._history is not None
                and self._history is getattr(self._codec, "office_history", None)
                and receipt._session() is not None):
            return self._history.during_readback(
                receipt.thread, result, timeout=timeout, accepted_ns=receipt._origin
            )
        return nullcontext()


PILOT_SECONDS = 1800


def pilot_marker(scope, expires):
    """The marker selects an existing binding. It never authorizes a request."""
    if type(expires) is not int:
        raise ValueError("invalid receipt expiry")
    data = json.dumps(scope, ensure_ascii=False, separators=(",", ":")).encode()
    return f"receipt-pair-v1 {hashlib.sha256(data).hexdigest()} {expires}\n".encode("ascii")


class _MarkedHistory(ReceiptHistory):
    """A release can prepare history only for its original dashboard binding."""

    def _enabled(self):
        if self._scope is None:
            return False
        try:
            if self._current() and _matches_file(self._path, self._marker):
                return True
        except (OSError, RuntimeError, ValueError):
            pass
        self.close()
        return False

    def _start(self):
        pass

    def arm(self, receipt):
        if not self.matches(receipt) or not self._enabled():
            return
        try:
            session = receipt._session()
        except Exception:
            session = None
        if session is None:
            self._detach()
            return
        self._start()
        super().arm(receipt)

    @contextmanager
    def waiting(self, receipt, result, timeout):
        if not self.matches(receipt) or not self._enabled():
            yield
            return
        try:
            meter = self._history
            if meter is not None:
                receipt._office_meter = meter, meter.submissions, meter.hits
            window = super().waiting(receipt, result, timeout)
        except Exception:
            self._detach()
            window = nullcontext()
        try:
            with window:
                yield
        finally:
            # No prepared copy survives a stop while the device was pending.
            self._enabled()


def _matches_file(path, data):
    return (path.is_absolute() and path.resolve(strict=True) == path and path.is_file()
            and path.stat().st_size == len(data) and path.read_bytes() == data)


class ReceiptPilot(_MarkedHistory):
    """One startup opt-in. Removing or replacing the marker ends this run."""

    def __init__(self, scope, path, expires):
        super().__init__(*scope, prepare_pair=True)
        self._marker = pilot_marker(self._scope, expires)
        self._path = Path(path)
        remaining = expires - time.time()
        self._expires = expires
        self._deadline = time.monotonic() + remaining
        self._end = None
        if not 0 < remaining <= PILOT_SECONDS or not self._enabled():
            self.close()

    def _current(self):
        return time.monotonic() < self._deadline and time.time() < self._expires

    def close(self):
        if self._end is not None:
            self._end.cancel()
            self._end = None
        super().close()

    def _start(self):
        if self._end is None:
            loop = asyncio.get_running_loop()
            self._end = loop.call_later(self._deadline - time.monotonic(), self.close)


def receipt_marker(scope, binding_bytes):
    """A distinct, revocable performance setting. It grants no device access."""
    fingerprint = hashlib.sha256(binding_bytes).hexdigest()
    data = json.dumps([*scope, fingerprint], ensure_ascii=False, separators=(",", ":")).encode()
    return f"receipt-history-v1 {hashlib.sha256(data).hexdigest()}\n".encode("ascii")


def _latest_scene_ack(repo, thread, message, followup):
    """Require the committed human/ACK pair, optionally followed by the current human."""
    if (not message or not followup or message == followup
            or repo.projection_status(thread) != "ready"):
        return False
    end = repo.head(thread)
    rows = repo.range_rows(thread, max(0, end - 3), end)
    if len(rows) < 2 or rows[-1].seq != end:
        return False
    if rows[-1].role == "human":
        if len(rows) != 3 or rows[-1].message_id != followup or rows[-2].seq + 1 != end:
            return False
        rows = rows[:-1]
    user, ack = rows[-2:]
    if (user.role != "human" or user.message_id != message or ack.role != "ai"
            or user.seq + 1 != ack.seq or not ack.message_id):
        return False
    event = json.loads(ack.message_json)
    return (event["type"] == "ai" and event["data"]["id"] == ack.message_id
            and event["data"]["additional_kwargs"].get("office_power_ack_for") == message
            and repo.head(thread) == end and repo.projection_status(thread) == "ready")


def _plain_tail(anchor, tail, *, command=None, text=None):
    """Encode only the public history representation, with no prompt text on the wire."""
    from langchain_core.messages import messages_from_dict
    from octop.api.routers.chat.serialize import _serialize_history_message

    if any(len(r.message_json) > 16384 for r in tail):
        return None
    messages = messages_from_dict([json.loads(r.message_json) for r in tail])
    if any(m.type != r.role for r, m in zip(tail, messages, strict=True)):
        return None
    if command is None:
        timing = messages[1].response_metadata.get("office_room_timing")
        if (not isinstance(timing, dict) or timing.get("dashboard_read_notice") != 1
                or "office_power_ack_for" in messages[1].additional_kwargs):
            return None
    elif messages[1].additional_kwargs.get("office_power_ack_for") != command or messages[-1].content != text:
        return None
    entries = []
    for i, (r, m) in enumerate(zip(tail, messages, strict=True)):
        role = "ai" if i % 2 or i == len(tail) - 1 else "human"
        if (r.role != role or not r.message_id or m.id != r.message_id
                or type(m.content) is not str or not 0 < len(m.content) <= 2048):
            return None
        # Only the exact text-only representation used by the history API.
        # Tools, usage, attachments and any future extra fields need a refresh.
        entry = _serialize_history_message(m)
        stamp = entry.get("timestamp") if entry else None
        if type(stamp) is not int or stamp <= 0 or entry != {
            "role": "assistant" if role == "ai" else "user", "id": m.id, "timestamp": stamp,
            "content": [{"type": "text", "text": m.content}],
        }:
            return None
        entries.append([m.id, stamp, m.content])
    data = json.dumps([anchor.message_id, entries], ensure_ascii=False, separators=(",", ":"))
    return {"anchor": anchor.message_id, "rows": [r[:2] for r in entries],
            "sha256": hashlib.sha256(data.encode()).hexdigest()}


def _committed_tail(repo, thread, message, text):
    """Keep the usual receipt. Optionally reconcile one preceding dashboard read."""
    if repo.projection_status(thread) != "ready":
        return None
    rows, _ = repo.page(thread, limit=8)
    # The command and ACK may be followed by one question before the result.
    if len(rows) >= 4 and rows[-3].message_id == message:
        count = 3
    elif len(rows) >= 6 and rows[-5].message_id == message:
        count = 5
    else:
        return None
    anchor, tail = rows[-count - 1], rows[-count:]
    if (not anchor.message_id or tail[-1].message_id != f"lamp-readback:{message}"
            or any(r.seq != anchor.seq + i for i, r in enumerate(tail, 1))
            or len({r.message_id for r in [anchor, *tail]}) != count + 1):
        return None
    payload = _plain_tail(anchor, tail, command=message, text=text)
    if payload is None:
        return None
    # A client with optimistic IDs needs an earlier saved anchor. Only an
    # adjacent plain read from this same page is eligible. Never cross a gap.
    if len(rows) >= count + 3:
        prior, question, answer = rows[-count - 3:-count]
        if (prior.message_id and question.role == "human" and answer.role == "ai"
                and prior.seq + 1 == question.seq == answer.seq - 1
                and len({r.message_id for r in rows[-count - 3:]}) == count + 3):
            try:
                previous = _plain_tail(prior, [question, answer])
            except (ValueError, KeyError, TypeError, AttributeError):
                # A legacy or unreadable optional pair cannot invalidate the receipt.
                previous = None
            if previous is not None:
                payload["previous"] = previous
    if repo.head(thread) != tail[-1].seq or repo.projection_status(thread) != "ready":
        return None
    return payload


class RegisteredHistory(_MarkedHistory):
    """Recheck the registration and switch on every turn and while waiting.

    The switch can survive a restart. Prepared objects never survive the
    original short timeout. No access decision or device reading is retained.
    """

    def __init__(self, scope, path, binding_path, binding_bytes):
        super().__init__(*scope, prepare_pair=True)
        self._marker = receipt_marker(scope, binding_bytes)
        self._path = Path(path)
        self._binding = Path(binding_path)
        self._size = len(binding_bytes)
        self._digest = hashlib.sha256(binding_bytes).digest()
        self._enabled()

    def arm(self, receipt):
        super().arm(receipt)
        if self._history is not None and self.matches(receipt):
            # A new authenticated request advances this token before it reads
            # history. An unfinished decode yields even if the graph is busy.
            # Completed copies still require identical bytes and live opt-in.
            self._history.use_when = self._still_registered
            history = self._history
            if not hasattr(history, "_registration"):
                history._registration = object()
            receipt._history_registration = history._registration
            history.previous_turn = getattr(history, "_foreground", None)
            history.foreground_message = getattr(receipt, "message", None)
            history._foreground = receipt._history_turn = object()
            # An authenticated dashboard request already holds this lock.
            # Observe it only. Never acquire it or queue behind the request.
            locks = getattr(receipt.manager, "_thread_execution_locks", None)
            lock = locks.get((receipt.agent, receipt.thread)) if type(locks) is dict else None
            history.followup = None
            if type(lock) is asyncio.Lock and lock.locked():
                with history._lock:
                    generation = history._generation
                history.followup = lock, generation
                wake = getattr(history, "wake_receipt", None)
                if wake is not None:
                    wake()

    def waiting(self, receipt, result, timeout):
        history = self._history
        turn = getattr(receipt, "_history_turn", None)
        if (history is None or turn is None or not self.matches(receipt)
                or getattr(receipt, "_history_registration", None) is not history._registration):
            return nullcontext()
        if getattr(receipt, "_allow_queries", False) is True:
            return self._interactive(receipt, result, timeout, history, turn)
        if history._foreground is not turn:
            return nullcontext()
        return super().waiting(receipt, result, timeout)

    @contextmanager
    def _interactive(self, receipt, result, timeout, history, turn):
        """Allow one new preparation after a subsequent foreground read finishes."""
        loop = asyncio.get_running_loop()
        until = loop.time() + timeout
        timer = None
        waiting = super().waiting
        with ExitStack() as windows:
            if history._foreground is turn:
                windows.enter_context(waiting(receipt, result, timeout))

            def check():
                nonlocal timer
                timer = None
                remaining = until - loop.time()
                if (remaining <= PAIR_DELAY or result.done() or history is not self._history
                        or history.wake_receipt is not wake or history.followup is None):
                    return
                lock, generation = history.followup
                locks = getattr(receipt.manager, "_thread_execution_locks", None)
                if type(locks) is not dict or locks.get((receipt.agent, receipt.thread)) is not lock:
                    return
                if lock.locked():
                    wake()
                    return
                # A graph read took place during the follow-up. The optional
                # worker still yields to the next request and the field result.
                with history._lock:
                    if history._generation <= generation:
                        return
                history.wake_receipt = None
                try:
                    windows.enter_context(waiting(receipt, result, remaining))
                except Exception:
                    pass  # The original, validated foreground read still runs.

            def wake():
                nonlocal timer
                if timer is None and not result.done() and loop.time() + PAIR_DELAY < until:
                    timer = loop.call_later(PAIR_DELAY, check)

            history.wake_receipt = wake
            try:
                if history._foreground is not turn and history.followup is not None:
                    wake()
                yield
            finally:
                if history.wake_receipt is wake:
                    history.wake_receipt = None
                if timer is not None:
                    timer.cancel()

    def _waiting_for_followup(self, receipt):
        """Only observe the very next dashboard turn. Never enter its graph."""
        history = self._history
        if (history is None or not self.matches(receipt)
                or getattr(receipt, "_history_registration", None) is not history._registration
                or history.previous_turn is not getattr(receipt, "_history_turn", None)
                or not history.followup or "session_lock" in receipt._times):
            return False
        lock, _ = history.followup
        locks = receipt.manager._thread_execution_locks
        return (locks.get((receipt.agent, receipt.thread)) is lock and lock.locked()
                and self._still_registered() and receipt._session() is not None)

    def committed_push(self, receipt, text):
        history = self._history
        if (history is None or not self.matches(receipt)
                or getattr(receipt, "_history_registration", None) is not history._registration
                or not self._still_registered()):
            return None
        manager = receipt.manager
        delta = _committed_tail(manager._repos.thread_message_repo, receipt.thread, receipt.message, text)
        if delta is None or history is not self._history or not self._still_registered():
            return None
        name = getattr(manager.get_row(receipt.agent), "name", None)
        return {"type": "dashboard_push", "agent_id": receipt.agent, "thread_id": receipt.thread,
                "agent_name": str(name).strip() if isinstance(name, str) and name.strip() else receipt.agent,
                "text": text, "office_receipt": delta}

    def after_query(self, receipt):
        """A drained foreground answer without a deferred device receipt."""
        history = self._history
        if (getattr(receipt, "used", None) is not False or not self.matches(receipt)
                or not isinstance(history, ReceiptPairHistory)
                or getattr(history, "wake_receipt", None) is not None
                or not getattr(history, "followup", None)):
            return
        lock, generation = history.followup
        locks = receipt.manager._thread_execution_locks
        if (locks.get((receipt.agent, receipt.thread)) is not lock or not lock.locked()
                or history._generation <= generation):
            return
        self._prepare_next_turn(receipt, releasing=lock)

    def after_delivery(self, receipt):
        """Only a confirmed, committed dashboard push may use this path."""
        self._prepare_next_turn(receipt)

    def _prepare_next_turn(self, receipt, *, releasing=None):
        """One optional decode when the foreground turn has finished.

        Only use the existing slot. No database access, refill, renewal, or
        follow-up action. The timer never retains the receipt or its session.
        """
        history = self._history
        turn = getattr(receipt, "_history_turn", None)
        if (not isinstance(history, ReceiptPairHistory) or not self.matches(receipt)
                or turn is None or turn is not history._foreground
                or getattr(receipt, "_history_registration", None) is not history._registration):
            return
        with history._lock:
            if history._busy or history._slot is None or history._slot[3] is not None:
                return
            generation = history._generation
            deadline = min(history._slot[2], history._clock() + 1.0)
        loop = asyncio.get_running_loop()

        def idle():
            return (self._history is history and history._foreground is turn
                    and history._generation == generation and history._clock() < deadline
                    and (releasing is None or not releasing.locked())
                    and getattr(self._codec, "office_history", None) is history)

        def prepare():
            try:
                if idle() and self._still_registered() and idle():
                    history.prepare_next(idle, generation)
            except Exception:
                pass  # A missing binding or a decoder failure leaves the live path intact.

        def submit():
            if idle():
                try:
                    loop.run_in_executor(None, prepare)
                except RuntimeError:
                    pass  # Loop shutdown.

        loop.call_later(0.200, submit)

    async def scene_progress(self, receipt):
        """A transient owner-only measurement. Do not append or refresh chat here."""
        from octop.infra.agents.dashboard_read import _authorized
        from octop.infra.utils.asyncio import offload

        if not self._waiting_for_followup(receipt):
            return
        manager, scope = receipt.manager, self._scope
        thread, message, followup = receipt.thread, receipt.message, self._history.foreground_message

        def authorized():
            return _authorized(manager._repos, *scope) and _latest_scene_ack(
                manager._repos.thread_message_repo, thread, message, followup,
            )

        if manager.employee_resources is not None:
            await manager.employee_resources.authorize(receipt.actor, receipt.agent, prepared=True)
        if not await offload(authorized) or not self._waiting_for_followup(receipt):
            return
        label, count = receipt._scene
        await receipt.gateway.ws_hub.push_to_user(receipt.actor, {
            "type": "office_scene_readback", "agent_id": receipt.agent, "thread_id": receipt.thread,
            "message_id": receipt.message, "scene": label, "verified_targets": count,
        })
        receipt._mark("scene_progress")

    def _still_registered(self):
        # This runs off the event loop. Never close or detach the owner here.
        return self._current() and _matches_file(self._path, self._marker)

    def _current(self):
        p = self._binding
        return (p.is_absolute() and p.resolve(strict=True) == p and p.is_file()
                and p.stat().st_size == self._size and hashlib.sha256(p.read_bytes()).digest() == self._digest)


GROUP_HOST = "office-group-receipt-r2959"
GROUP_RECEIPT_SHA = "df311e32cc6e3e8e7fe39d496af2c2b3dc3bbd5dec5c873a31b59216fb03b1e4"
GROUP_READ_SHA = "013fc84f99086d5a03a457efd21625c7deef03c72b4a20104552b572371345c3"


def build_receipt_overlay(source: bytes, *, group=False) -> bytes:
    """Only replace the pinned receipt's existing wait, preserving its timeout."""
    text = source.decode("utf-8").replace("\r\n", "\n")
    if hashlib.sha256(text.encode()).hexdigest() != (GROUP_RECEIPT_SHA if group else RECEIPT_SHA):
        raise ValueError("unverified office receipt module")
    arm = "        self.used = False"
    wait = "                    await asyncio.wait((result,), timeout=_RECEIPT_QUEUE_SECONDS)"
    measured = '        self._mark("history")'
    if any(text.count(line) != 1 for line in (arm, wait, measured)):
        raise ValueError("unexpected receipt layout")
    text = text.replace(arm, arm + """
        self._history_owner = globals().get("_office_receipt_pilot")
        if self._history_owner is None:
            self._history_owner = getattr(manager, "office_receipt_history", None)
        if self._history_owner is not None:
            try:
                self._history_owner.arm(self)
            except Exception:
                self._history_owner = None""")
    text = text.replace(wait, """                    from contextlib import nullcontext
                    window = nullcontext()
                    if self._history_owner is not None:
                        try:
                            window = self._history_owner.waiting(self, result, _RECEIPT_QUEUE_SECONDS)
                        except Exception:
                            pass
                    with window:
                        await asyncio.wait((result,), timeout=_RECEIPT_QUEUE_SECONDS)""")
    text = text.replace(measured, measured + """
        meter = getattr(self, "_office_meter", None)
        if meter is not None:
            history, submitted, hits = meter
            self._mark("receipt_pilot")
            if history.submissions > submitted:
                self._mark("receipt_submitted")
            if history.hits > hits:
                self._mark("receipt_reused")""")
    compile(text, "<office-receipt>", "exec")
    return text.encode()


def build_query_overlay(source: bytes) -> bytes:
    """Extend the pinned group-capable host, with legacy delivery by default."""
    body = build_receipt_overlay(source, group=True)
    commit = "        appended = await harness.aappend_messages("
    append = "            manager._repos.thread_message_repo.append_if_ready("
    notify = "            await self.gateway.notify_dashboard_push(session, self.agent, text)"
    text = body.decode()
    if any(text.count(line) != 1 for line in (commit, append, notify)):
        raise ValueError("unexpected dashboard receipt layout")
    # Extend the existing notification only after both storage calls succeeded.
    text = text.replace(commit, "        inserted = 0\n" + commit)
    text = text.replace(append, "            inserted = " + append.lstrip())
    body = text.replace(notify, """            frame = None
            if inserted == 1 and not self._group and hasattr(self._history_owner, "committed_push"):
                try:
                    frame = await offload(self._history_owner.committed_push, self, text)
                except Exception as exc:
                    logger.debug("Dashboard receipt delta unavailable (%s)", type(exc).__name__)
                if frame is not None and not await offload(
                    _authorized, manager._repos, self.actor, self.agent, self.thread, self.session, self.model
                ):
                    return
                if self._session() is None:
                    return
            if frame is None:
                await self.gateway.notify_dashboard_push(session, self.agent, text)
            else:
                await self.gateway.ws_hub.push_to_user(self.actor, frame)
                self._delta_delivered = True""").encode()
    # The public name is resolved by the dashboard at construction time.
    # Preserve the whole authenticated offer and final delivery path. The
    # opt-in only changes when the delivery joins the ordinary session queue.
    body += r"""

_OriginalPowerReceipt = DashboardPowerReceipt


class DashboardPowerReceipt(_OriginalPowerReceipt):
    _allow_queries = False

    _scene = None

    def offer(self, message, name, goal, result, *, allow_queries=False, scene=None):
        if self.used:
            return False
        if scene is not None and (
            allow_queries is not True or type(scene) is not tuple or len(scene) != 2
            or type(scene[0]) is not str or not re.fullmatch(r"[\w -]{1,48}", scene[0])
            or type(scene[1]) is not int or not 1 <= scene[1] <= 128
        ):
            return False
        self._allow_queries = allow_queries is True
        self._scene = scene
        if super().offer(message, name, goal, result):
            return True
        self._scene = None
        self._allow_queries = False
        return False

    offer.supports_power_query = True
    offer.supports_scene_query = True

    async def _open_wait(self, result):
        # Give the ACK turn time to save its history. This wait never reserves
        # the session. A fast field result wins immediately in either phase.
        owner = self._history_owner
        if owner is not None:
            await asyncio.wait((result,), timeout=0.250)
            if result.done():
                return
            # Capture the current generation only now. A concurrent query may
            # consume a matching copy or invalidate it. No lock, database read,
            # device decision or permissions are carried across this wait.
            remaining = _RECEIPT_QUEUE_SECONDS - (time.perf_counter_ns() - self._origin) / 1e9
            if remaining > 0:
                try:
                    with owner.waiting(self, result, remaining):
                        await asyncio.wait((result,))
                except Exception:
                    # History preparation is optional. A failed context must
                    # neither drop the actual receipt nor repeat a command.
                    pass
        if not result.done():
            await asyncio.wait((result,))

    async def _complete(self, name, goal, result, key):
        if self._allow_queries and not result.done():
            # Both locks, authorization and adjacent ACK checks remain in
            # the original final delivery, after the field result.
            await self._open_wait(result)
        if self._scene:
            self._scene_verified = (not result.cancelled() and result.exception() is None
                                    and result.result() is True)
        notice = None
        if self._scene and self._scene_verified and self._history_owner is not None:
            notice = asyncio.create_task(self._progress_if_busy(), name="office-scene-progress")
        try:
            await super()._complete(name, goal, result, key)
        finally:
            if notice is not None:
                notice.cancel()
        if (getattr(self, "_delta_delivered", False) and not result.cancelled()
                and result.exception() is None and result.result() is True
                and hasattr(self._history_owner, "after_delivery")):
            try:
                self._history_owner.after_delivery(self)
            except Exception as exc:
                logger.debug("History preparation unavailable (%s)", type(exc).__name__)

    async def _progress_if_busy(self):
        # A short uncontended handoff needs only the normal durable receipt.
        try:
            await asyncio.sleep(0.040)
            if "session_lock" not in self._times:
                async with asyncio.timeout(0.5):
                    await self._history_owner.scene_progress(self)
        except Exception as exc:
            logger.debug("Scene progress unavailable (%s)", type(exc).__name__)

    async def _deliver(self, text):
        if self._scene:
            label, count = self._scene
            if self._scene_verified:
                text = (f"「{label}」已完成。房间复读 {count}/{count} 项到位，"
                        "其中 1 项有本次写入的网关确认。")
                self._group_metadata["office_scene"] = {
                    "status": "verified", "complete": True, "other_properties_unchanged": True,
                    "targets": count, "initially_at_goal": count - 1, "at_goal": count, "verified_writes": 1,
                }
            else:
                text = f"「{label}」网关已收令，整房结果仍待核对。请先查询状态，勿重复发送。"
        # Retain the original owner check, adjacent user/ACK check and deduplication.
        await super()._deliver(text)
""".encode("utf-8")
    compile(body, "<office-power-query>", "exec")
    return body


def build_notice_overlay(source: bytes) -> bytes:
    """Offer the current seed only after a matching, fully consumed dashboard stream."""
    if hashlib.sha256(source).hexdigest() != GROUP_READ_SHA:
        raise ValueError("unverified office dashboard reader")
    text = source.decode("utf-8")
    changes = (
        ("        async def events() -> AsyncIterator[Any]:", """
        async def events() -> AsyncIterator[Any]:
            observed = finished = failed = False"""),
        ("                if item is end:\n                    await worker\n                    return", """
                if item is end:
                    await worker
                    if (observed and finished and not failed and self.power is not None
                            and self._cancel is not None and not self._cancel.is_set()):
                        try:
                            owner = getattr(self.power, "_history_owner", None)
                            if owner is not None:
                                owner.after_query(self.power)
                        except Exception as exc:
                            logger.debug("Next history unavailable (%s)", type(exc).__name__)
                    return"""),
        ("""                    yield {
                        "type": "custom",""", """                    observed = True
                    yield {
                        "type": "custom","""),
        ("                    yield item\n                    advance.set()", """
                    if isinstance(item, dict):
                        kind = item.get("type")
                        if observed and kind == "state_snapshot":
                            finished = True
                        if kind in ("error", "hitl_required", "tool_call_chunk", "tool_result"):
                            failed = True
                    yield item
                    advance.set()"""),
    )
    for before, after in changes:
        if text.count(before) != 1:
            raise ValueError("unexpected dashboard stream layout")
        text = text.replace(before, after.lstrip("\n"))
    compile(text, "<office-dashboard-read>", "exec")
    return text.encode()


def pilot_sources(releases, *, group=False):
    """Rebuild the copies from the versions used by the pinned office launcher."""
    root = Path(releases)
    inputs = (
        ("moss_memory.storage.backends.sqlite_checkpoint",
         root / "office-recall-r1366/packages/moss_memory/storage/backends/sqlite_checkpoint.py",
         build_checkpoint_overlay),
        ("octop.infra.agents.dashboard_receipt",
         root / (GROUP_HOST if group else "office-projected-read-r2282") / "infra/agents/dashboard_receipt.py",
         build_query_overlay if group else build_receipt_overlay),
    )
    if group:
        inputs += (("octop.infra.agents.dashboard_read",
                    root / GROUP_HOST / "infra/agents/dashboard_read.py", build_notice_overlay),)
    result = {}
    for name, origin, build in inputs:
        if origin.resolve(strict=True) != origin:
            raise ValueError("unexpected office source path")
        result[name] = origin, build(origin.read_bytes())
    return result


def install_pilot(releases, staged, owner):
    if not isinstance(owner, ReceiptPilot):
        return False
    return _install(releases, staged, owner)


def _install(releases, staged, owner, *, group=False):
    """Fresh single-worker startup only, before importing the app or accepting traffic.

    No search path survives startup. A verification failure aborts this candidate
    process, so the supervisor can restore the original release without sharing
    partially imported modules with the live service.
    """
    import sys
    from importlib import import_module
    from importlib.util import find_spec

    if type(owner) not in (ReceiptPilot, RegisteredHistory) or not owner._enabled():
        return False
    staged = Path(staged)
    if not sys.dont_write_bytecode or staged.resolve(strict=True) != staged:
        raise ValueError("unexpected office pilot runtime")
    sources = pilot_sources(releases, group=group)
    if set(staged.iterdir()) != {staged / p.name for p, _ in sources.values()}:
        raise ValueError("unexpected office pilot files")
    for name, (origin, data) in sources.items():
        entry = staged / origin.name
        spec = find_spec(name)
        if (name in sys.modules or not spec or spec.origin != str(origin)
                or entry.resolve(strict=True) != entry or entry.read_bytes() != data):
            raise ValueError("unverified office pilot source")
    for name, (origin, _) in sources.items():
        package = import_module(name.rpartition(".")[0])
        original = package.__path__
        try:
            package.__path__ = [str(staged), *original]
            spec = find_spec(name)
            if name in sys.modules or not spec or spec.origin != str(staged / origin.name):
                raise ValueError("unexpected office pilot import")
            loaded = import_module(name)
            if loaded.__file__ != spec.origin:
                raise ValueError("unexpected office pilot module")
        finally:
            package.__path__ = original
    sys.modules["octop.infra.agents.dashboard_receipt"]._office_receipt_pilot = owner
    return True


def _dashboard(releases):
    """Resolve only the current employee's active binding from the local office DB."""
    import sqlite3
    from contextlib import closing

    home = releases.parent / "office-web"
    binding_path = home / ".mosswork/office-lamp-binding.json"
    if binding_path.resolve(strict=True) != binding_path or not binding_path.is_file():
        return None
    binding_bytes = binding_path.read_bytes()
    binding = json.loads(binding_bytes)
    uri = (home / "state/office.db").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=2)) as db:
        rows = db.execute(
            """SELECT t.user_id, t.agent_id, t.thread_id, t.session_key, t.model_ref, a.default_model
               FROM threads t JOIN agents a ON a.agent_id=t.agent_id AND a.user_id=t.user_id
               JOIN sessions s ON s.session_key=t.session_key AND s.agent_id=t.agent_id
                 AND s.user_id=t.user_id AND s.thread_id=t.thread_id
               WHERE t.thread_id=? AND t.user_id=? AND t.channel_type='dashboard'
                 AND s.channel_type='dashboard' AND a.enabled=1""",
            (binding["thread"], int(binding["actor"])),
        ).fetchall()
    if len(rows) != 1:
        return None
    actor, agent, thread, session, model, default = rows[0]
    return (actor, agent, thread, session, model or default), binding_path, binding_bytes


def start_registered_pilot(releases, staged, marker, expires):
    selected = _dashboard(releases)
    if selected is None:
        return False
    owner = ReceiptPilot(selected[0], marker, expires)
    return install_pilot(releases, staged, owner)


def start_registered_history(releases, staged, marker, *, group=False):
    """Activate an existing local setting without creating or modifying it."""
    selected = _dashboard(releases)
    if selected is None:
        return False
    scope, binding_path, raw = selected
    owner = RegisteredHistory(scope, marker, binding_path, raw)
    if not owner._enabled():
        return False
    if group:
        return _install(releases, staged, owner, group=True)
    return _install(releases, staged, owner)


WEB_LAUNCHER_SHA = "32452a902ad797cb5f3b4dd3372b006c4dc714e5a4a21c7425327de9ba772937"


def build_history_launcher(source, helper_digest):
    """Add one verified module pair to the office launcher, without changing its task."""
    if hashlib.sha256(source).hexdigest() != WEB_LAUNCHER_SHA:
        raise ValueError("unverified office launcher")
    if (not isinstance(helper_digest, str) or len(helper_digest) != 64
            or any(ch not in "0123456789abcdef" for ch in helper_digest)):
        raise ValueError("invalid office history digest")
    anchor = b'                _context_os.environ["MOSSWORK_OFFICE_ASYNC_ACK"] = "1"'
    if source.count(anchor) != 1:
        raise ValueError("unexpected office launcher layout")
    block = f"""
                _pair_dir = _read_root.parent / "office-history-{helper_digest[:16]}"
                _pair_flag = _pair_dir / "receipt-marker.txt"
                _pair_src = _pair_dir / "office_history_ready.py"
                _pair_active = False
                if _pair_flag.is_file():
                    if (_pair_src.resolve(strict=True) != _pair_src
                            or _read_digest(_pair_src.read_bytes()).hexdigest() != {helper_digest!r}):
                        raise RuntimeError("unverified receipt package")
                    _pair_boot = runpy.run_path(str(_pair_src))
                    _pair_active = _pair_boot["start_registered_history"](
                        _read_root.parent, _pair_dir / "modules", _pair_flag)
                record("office-receipt-history-v1", active=bool(_pair_active))
"""
    updated = source.replace(anchor, anchor + block.encode())
    compile(updated, "office-web.py", "exec")
    return updated


# Migrate the registered dashboard and its two history modules together. The
# previous host, loader and registration stay intact for rollback.
REGISTERED_LAUNCHER_SHA = "65d59e9bf113ce49989d5f68268db509ea7ffc279b12a8da13c1f064dc1fd3c2"
REGISTERED_HELPER_SHA = "2e20780e1b9031fd1178316673da581643e0e3d10491001762d3e7d51976ef12"
REGISTERED_READ_SHA = "5439380e12ae15c8550b20e89082aaf8c31b2887ff1b8418dd9762cc68379ed2"


ACTIVE_GROUP_LAUNCHER_SHA = "58cfcddd79cbb284dac6960e3cffc60e574690a0575d6608f2f5a1f2db904642"
ACTIVE_GROUP_HELPER_SHA = "93bcf4168c32ae60fa4c172c616bf2d9f12cd339a49cde73dbf8190ab23a2789"


ACTIVE_QUERY_LAUNCHER_SHA = "3983d025b260be996a9106436dfd9b3f987705b4ffadd8992a32cd98bc285d28"
ACTIVE_QUERY_HELPER_SHA = "57e73c7171055bf7c62ddd6f764a4f5d352341d46b2604621d37e785f2b7e5a0"


ACTIVE_OPEN_LAUNCHER_SHA = "463f63bcbca06271d975bed56eb123663b5cf8c0985812c873843cc7c386dc91"
ACTIVE_OPEN_HELPER_SHA = "da361db6051c60e0411fbd0947f30b43ca0f7ce70a09e3feb347776997fb9d76"


ACTIVE_SCENE_LAUNCHER_SHA = "47c95d6e532d0caa9f78b0f5ac59b2c0f7d2fcc00879ce0ee118ed119cb6d473"
ACTIVE_SCENE_HELPER_SHA = "cc4926f592ef87b405fb88e866924121605beb50088b076863976956ac0c0352"


ACTIVE_FOLLOWUP_LAUNCHER_SHA = "65b808f3618534778c34063b9310f322561134d3e900cab47f64a68bc447f301"
ACTIVE_FOLLOWUP_HELPER_SHA = "98716d450aae7b8ccff708bf96c5b27a16961f28c6559ec104c8b473ffdb8c24"


ACTIVE_HEAD_LAUNCHER_SHA = "62155cb8c6a2b9be9a80675b7fc931ec6222fb7ca00f68591e9bd1cb6ddceb47"
ACTIVE_HEAD_HELPER_SHA = "12d05c9590013ebd162dd98b5944e63c862be44054f241bbec3ba100b9a71a62"


ACTIVE_COUNT_LAUNCHER_SHA = "0c9d581da16343eeb151fc30a99a32eed7e5b61a56bed87369cd549d5fe30274"
ACTIVE_COUNT_HELPER_SHA = "c58ed6eaa84026ae0b9ec75509df9f77dc61e78afe44f5f5fe959e17abaa0a4b"

# Office launcher with committed dashboard delivery and empty recall replay.
ACTIVE_COMMITTED_LAUNCHER_SHA = "e7ef9d9a3d03c816ee520cea6ceff7269bead3d6f90a60cc13b37bff0a868366"
ACTIVE_COMMITTED_HELPER_SHA = "82a8d06c0f88d5a1ce250d01629910c4ef1389d78c62556678b4f0172e4e3a6f"

ACTIVE_TEXT_LAUNCHER_SHA = "4c11d713ef0b0ee081cdb754b272a92ee54390ada10986bbbc7b219c973fb105"
ACTIVE_TEXT_HELPER_SHA = "2b5c9b2d5f060a746f471f3b14a5a15bb233f844d3588f228cdf828bd2fc08ce"


ACTIVE_READ_LAUNCHER_SHA = "d9153b70a6bb2d4ef4e1304c8dc7460e10a384aadcddfadf3da63c3b302983d1"
ACTIVE_READ_HELPER_SHA = "80c178deb8fffad8945003011ba030530123df3c902324f1ee0ffcc3a231c9fc"


def _active_helper(origin):
    if origin == ACTIVE_READ_LAUNCHER_SHA:
        return ACTIVE_READ_HELPER_SHA
    if origin == ACTIVE_TEXT_LAUNCHER_SHA:
        return ACTIVE_TEXT_HELPER_SHA
    if origin == ACTIVE_COMMITTED_LAUNCHER_SHA:
        return ACTIVE_COMMITTED_HELPER_SHA
    if origin == ACTIVE_COUNT_LAUNCHER_SHA:
        return ACTIVE_COUNT_HELPER_SHA
    if origin == ACTIVE_HEAD_LAUNCHER_SHA:
        return ACTIVE_HEAD_HELPER_SHA
    if origin == ACTIVE_FOLLOWUP_LAUNCHER_SHA:
        return ACTIVE_FOLLOWUP_HELPER_SHA
    if origin == ACTIVE_OPEN_LAUNCHER_SHA:
        return ACTIVE_OPEN_HELPER_SHA
    if origin == ACTIVE_SCENE_LAUNCHER_SHA:
        return ACTIVE_SCENE_HELPER_SHA
    if origin == ACTIVE_QUERY_LAUNCHER_SHA:
        return ACTIVE_QUERY_HELPER_SHA
    if origin == ACTIVE_GROUP_LAUNCHER_SHA:
        return ACTIVE_GROUP_HELPER_SHA
    if origin == REGISTERED_LAUNCHER_SHA:
        return REGISTERED_HELPER_SHA
    raise ValueError("unverified registered launcher")


def build_group_launcher(source, digest):
    """Advance exactly one pinned launcher without removing its other startup hooks."""
    origin = hashlib.sha256(source).hexdigest()
    previous = _active_helper(origin)
    if (not isinstance(digest, str) or len(digest) != 64
            or digest in (REGISTERED_HELPER_SHA, ACTIVE_GROUP_HELPER_SHA, ACTIVE_QUERY_HELPER_SHA,
                          ACTIVE_SCENE_HELPER_SHA, ACTIVE_OPEN_HELPER_SHA, ACTIVE_FOLLOWUP_HELPER_SHA,
                          ACTIVE_HEAD_HELPER_SHA, ACTIVE_COUNT_HELPER_SHA, ACTIVE_COMMITTED_HELPER_SHA,
                          ACTIVE_TEXT_HELPER_SHA, ACTIVE_READ_HELPER_SHA)
            or any(ch not in "0123456789abcdef" for ch in digest)):
        raise ValueError("invalid group helper digest")
    replacements = [
        ("office-projected-read-r2282", GROUP_HOST),
        (REGISTERED_READ_SHA, GROUP_READ_SHA),
        (RECEIPT_SHA, GROUP_RECEIPT_SHA),
        ("office-history-" + REGISTERED_HELPER_SHA[:16], "office-history-" + digest[:16]),
        (REGISTERED_HELPER_SHA, digest),
        ('_pair_dir / "modules", _pair_flag)', '_pair_dir / "modules", _pair_flag, group=True)'),
    ]
    if origin != REGISTERED_LAUNCHER_SHA:
        # Only the pinned history helper changes for an existing group host.
        replacements = [
            ("office-history-" + previous[:16], "office-history-" + digest[:16]),
            (previous, digest),
        ]
    for old, new in replacements:
        if source.count(old.encode()) != 1:
            raise ValueError("unexpected registered launcher layout")
        source = source.replace(old.encode(), new.encode())
    compile(source, "office-web.py", "exec")
    return source


def stage_registered_history(releases, source, helper, digest, *, group=False):
    """Stage immutable, versioned copies. The deployment owner switches the idle web service."""
    updated = (build_group_launcher if group else build_history_launcher)(source, digest)
    if hashlib.sha256(helper).hexdigest() != digest:
        raise ValueError("office history module changed")
    if releases.resolve(strict=True) != releases:
        raise ValueError("unexpected office release root")
    selected = _dashboard(releases)
    if selected is None:
        raise ValueError("no unique registered dashboard")
    scope, _, raw = selected
    if group:
        # Never turn a missing or stale performance setting back on during upgrade.
        previous = _active_helper(hashlib.sha256(source).hexdigest())
        prior = releases / ("office-history-" + previous[:16])
        marker = prior / "receipt-marker.txt"
        entry = prior / "office_history_ready.py"
        if (marker.resolve(strict=True) != marker or marker.read_bytes() != receipt_marker(scope, raw)
                or entry.resolve(strict=True) != entry
                or hashlib.sha256(entry.read_bytes()).hexdigest() != previous):
            raise ValueError("unverified prior registration")
        read = releases / GROUP_HOST / "infra/agents/dashboard_read.py"
        if read.resolve(strict=True) != read or hashlib.sha256(read.read_bytes()).hexdigest() != GROUP_READ_SHA:
            raise ValueError("unverified group reader")
    files = pilot_sources(releases, group=True) if group else pilot_sources(releases)
    root = releases / ("office-history-" + digest[:16])
    root.mkdir()
    modules = root / "modules"
    modules.mkdir()
    for original, data in files.values():
        with (modules / original.name).open("xb") as fp:
            fp.write(data)
    with (root / "office_history_ready.py").open("xb") as fp:
        fp.write(helper)
    marker = root / "receipt-marker.txt"
    with marker.open("xb") as fp:
        fp.write(receipt_marker(scope, raw))
    return updated, marker
