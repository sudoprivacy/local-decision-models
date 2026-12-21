"""Optional preparation after an authenticated office conversation opens.

Use only with the pinned checkpoint overlay and the existing receipt owner.
The application supplies the registered database path, never a URL parameter.
Opening a view does not create an agent, write a checkpoint, or read a device.
"""

import asyncio
import hashlib
import sqlite3
import time
from contextlib import closing, nullcontext
from pathlib import Path
from types import SimpleNamespace

from office_history_ready import (
    CHECKPOINT_SHA,
    MAX_AGE,
    MAX_BYTES,
    MIN_BYTES,
    ReceiptPairHistory,
    RegisteredHistory,
    _policy,
)

OPEN_BUDGET = 1.0
HISTORY_SHA = "992f95809a284ac0a2b02c6d6e16c3283d9bcf30648962a273723abf3526460b"


class _SnapshotFound(Exception):
    """Stop only the disposable reader before it constructs a large snapshot."""


class _Probe:
    def __init__(self, available):
        self.available = available
        self.raw = None

    def reading(self, config, channels):
        return nullcontext()

    def decode(self, base, data):
        if not self.available():
            raise InterruptedError
        kind, raw = data
        if kind == "msgpack" and type(raw) is bytes and MIN_BYTES <= len(raw) <= MAX_BYTES:
            self.raw = raw
            raise _SnapshotFound
        return base.loads_typed(data)


def _snapshot(saver_type, path, config, available):
    # Never install the probe on a live codec. It may exit from inside a cursor.
    probe = _Probe(available)
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0)) as db:
        db.set_progress_handler(lambda: int(not available()), 500)
        reader = saver_type(db)
        reader.is_setup = True
        reader.codec.office_history = probe
        try:
            reader.get_delta_channel_history(config=config, channels=["messages"])
        except _SnapshotFound:
            return probe.raw
    return None


def prime(history, saver, path, generation, deadline, config):
    """Worker: no waiting for the registered saver, writes, or in-flight requests."""
    def available():
        return history._generation == generation and history._clock() < deadline

    try:
        key = config["configurable"]
        if (key["thread_id"] != history._thread or key.get("checkpoint_ns", "") != ""
                or getattr(saver, "_office_history_sha", None) != CHECKPOINT_SHA
                or saver.codec.office_history is not history or not available()):
            return False
        policy = _policy(saver.codec.base)
        if policy is None or not path.is_absolute() or path.resolve(strict=True) != path:
            return False
        raw = _snapshot(type(saver), path, config, available)
        if raw is None or not available() or saver.codec.office_history is not history:
            return False
        with history._lock:
            if not available() or history._busy or history._slot is not None:
                return False
            history._slot = policy, raw, history._clock() + MAX_AGE, None
        # Same policy checks, interruptible decoder and single-use copies
        # as receipt preparation. A send can always take the original path.
        return history.prepare(available, generation)
    except Exception:
        # The foreground path reads the live database and propagates errors.
        return False


class OpenOnView:
    """Use the existing attachment, cancellation and expiry paths unchanged."""

    def __init__(self, owner, database=None, *, enabled=None, report=None):
        if not isinstance(owner, RegisteredHistory):
            raise TypeError("expected the registered receipt owner")
        self.owner = owner
        self.database = Path(database) if database is not None else None
        self.enabled = enabled
        self.report = report

    def after_page(self, server, user, row, page, *, offset, cursor, as_user):
        owner = self.owner
        if (as_user is not None or offset != 0 or cursor is not None
                or page.get("turn_active") is not False or page.get("history_loading") is not False
                or page.get("history_status") != "ready" or page.get("hitl_pending")
                or page.get("thread_id") != row.thread_id or row.channel_type != "dashboard"
                or type(user.id) is not int or row.user_id != user.id or owner._scope is None
                or owner._scope[:4] != (user.id, row.agent_id, row.thread_id, row.session_key)
                or not owner._enabled() or owner._history is not None):
            return
        if self.enabled is not None and not self.enabled():
            return
        manager = server.app_runtime.agent_registry
        gateway = server.app_runtime.gateway

        def session():
            auth = gateway.require_session(row.agent_id, row.session_key)
            if (auth.user_id == user.id and auth.agent_id == row.agent_id
                    and auth.thread_id == row.thread_id and auth.session_key == row.session_key
                    and auth.channel_type == "dashboard"):
                return auth
            return None

        model = row.model_ref or manager.get_row(row.agent_id).default_model
        scope = SimpleNamespace(actor=user.id, agent=row.agent_id, thread=row.thread_id,
                                session=row.session_key, model=model, manager=manager, _session=session)
        started = time.monotonic()
        owner.arm(scope)
        history = owner._history
        if not isinstance(history, ReceiptPairHistory):
            if self.report:
                self.report("unattached", elapsed_ms=round(1000 * (time.monotonic() - started)))
            return
        try:
            loop = asyncio.get_running_loop()
            harness = manager.get_agent(row.agent_id)
            memory = harness._checkpointer_instance
            saver = memory._checkpointer
            database = self.database or Path(memory._backend._db_path)
            cfg = {"configurable": {"thread_id": row.thread_id, "checkpoint_ns": ""}}
            work = loop.run_in_executor(None, prime, history, saver, database,
                                        history._generation, started + OPEN_BUDGET, cfg)
        except Exception:
            owner._detach()
            if self.report:
                self.report("unavailable", elapsed_ms=round(1000 * (time.monotonic() - started)))
            return
        if self.report is not None:
            def measure(future):
                if future.cancelled() or self.owner._history is not history:
                    return
                elapsed = round(1000 * (time.monotonic() - started))
                try:
                    ready = future.result()
                except Exception:
                    ready = False
                self.report("ready" if ready else "skipped", elapsed_ms=elapsed)
                if ready:
                    loop.call_later(0.5, check)

            def check():
                # Only count a hit before receipt preparation can provide another copy.
                if self.owner._history is not history or history.submissions:
                    return
                if history.hits:
                    self.report("consumed", elapsed_ms=round(1000 * (time.monotonic() - started)))
                elif history._generation == 0 and time.monotonic() - started < MAX_AGE:
                    loop.call_later(0.5, check)

            work.add_done_callback(measure)


def build_page_overlay(source: bytes) -> bytes:
    """Instrument successful, already authorized views in a staged worker only."""
    text = source.decode("utf-8").replace("\r\n", "\n")
    if hashlib.sha256(text.encode()).hexdigest() != HISTORY_SHA:
        raise ValueError("unverified dashboard history route")
    start = "    return {\n        **local_state,"
    end = '        "hitl_policy": _hitl_policy_payload(row),\n    }'
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError("unexpected history layout")
    text = text.replace(start, start.replace("return {", "page = {"))
    text = text.replace(end, end + """
    observer = globals().get("_office_open_history")
    if observer is not None:
        try:
            observer.after_page(server, user, row, page, offset=offset, cursor=cursor, as_user=as_user)
        except Exception:
            pass
    return page""")
    compile(text, "<office-open-history>", "exec")
    return text.encode()
