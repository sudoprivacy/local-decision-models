"""Optional one-shot preparation of an office message snapshot.

Only for the dedicated, registered office conversation. The owner calls
prepare() on an idle worker AFTER a successful turn, and clear() on idle
expiry, cancellation, unbinding or shutdown. This module schedules no work.
The saver still reads the current row and validates external fields on every
request. No message reducer, final history, hardware reading or action is cached.
"""

import hashlib
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Lock, local

CHECKPOINT_SHA = "ea34180585fd40c09427a24476836b635fc818b79e4e2d7afa97f2686f9ece3d"
MIN_BYTES = 256 * 1024
MAX_BYTES = 2 * 1024 * 1024
MAX_AGE = 60.0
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
    return count == 1 and doc["channel_values"]["messages"] is snapshot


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
    """One pending payload or one fresh decoded object per saver, never shared."""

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
                or channels not in (["messages"], ("messages",))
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
                        self._slot = (*state.pending, self._clock() + MAX_AGE, None)
        finally:
            self._scope.state = previous

    def decode(self, base, data):
        """Called on the inner checkpoint only, after normal blob validation."""
        state = getattr(self._scope, "state", None)
        kind, raw = data
        if (
            state is None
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
                    if self._generation == state.generation:
                        state.ready = None
                        state.pending = policy, raw
                        self.hits += 1
                        return result
        result = base.loads_typed(data)
        from langgraph.checkpoint.serde.jsonplus import _DeltaSnapshot

        channels = result.get("channel_values") if type(result) is dict else None
        if type(channels) is dict and type(channels.get("messages")) is _DeltaSnapshot:
            state.pending = policy, raw
        return result

    def prepare(self, idle):
        """Do optional work outside the lock. A new read always takes priority."""
        with self._lock:
            if self._busy or self._slot is None or self._slot[3] is not None:
                return False
            (policy, raw, deadline, _), self._slot = self._slot, None
            generation = self._generation
            self._busy = True
        try:
            base = policy[0]
            def available():
                return idle() and generation == self._generation and self._clock() < deadline

            if not available() or not _plain_messages(raw, available):
                return False
            if _policy(base) != policy or not idle():
                return False
            with self._lock:
                if generation != self._generation:
                    return False
            result = _idle_decode(base, raw, available)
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
    reader = """    def get_delta_channel_history(self, *, config, channels):
        history = getattr(self.codec, "office_history", None)
        if history is None:
            return super().get_delta_channel_history(config=config, channels=channels)
        with history.reading(config, channels):
            return super().get_delta_channel_history(config=config, channels=channels)

"""
    if text.count(original) != 1 or text.count(entry) != 1:
        raise ValueError("unexpected saver layout")
    text = text.replace(original, hook).replace(entry, reader + entry)
    compile(text, "<office-checkpoint>", "exec")
    return text.encode()
