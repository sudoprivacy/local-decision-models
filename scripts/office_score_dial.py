"""One speculative, byte-free TCP dial for a dedicated office scoring client.

For measurement on a synchronous HTTP/1.0 model path only. Do not wrap a
shared application pool. The SDK retains ownership of HTTP, credentials and
timeouts. This module never submits a request or retries a failed exchange.
"""

from contextlib import contextmanager, suppress
from contextvars import ContextVar
from threading import Event, Lock, Thread
from time import monotonic

_ENDPOINT = ("127.0.0.1", 18769)
_TTL = 0.75


def _discard(stream):
    if stream is not None:
        with suppress(Exception):
            stream.close()


class _Dial:
    def __init__(self, owner):
        self.owner = owner
        self._deadline = monotonic() + _TTL
        self._lock = Lock()
        self._done = Event()
        self._stream = None
        self.used = False

    def _open(self):
        try:
            stream = self.owner.base.connect_tcp(*_ENDPOINT, timeout=0.25)
        except Exception:
            self.close()
            return
        with self._lock:
            if not self._done.is_set() and monotonic() < self._deadline:
                self._stream, stream = stream, None
        _discard(stream)
        if not self._done.wait(max(0, self._deadline - monotonic())):
            self.close()

    def _take(self):
        with self._lock:
            self._done.set()
            stream, self._stream = self._stream, None
        return stream

    def close(self):
        _discard(self._take())

    def claim(self):
        stream = self._take()
        if stream is None:
            return None
        try:
            if monotonic() < self._deadline and stream.get_extra_info("is_readable") is False:
                self.used = True
                return stream
        except Exception:
            pass
        _discard(stream)
        return None


class ScoreBackend:
    """Opt in for exactly one subsequent synchronous connect in this context."""

    def __init__(self, base):
        self.base = base
        self._current = ContextVar("office_score_dial", default=None)

    def start(self):
        dial = _Dial(self)
        try:
            Thread(target=dial._open, name="office-score-dial", daemon=True).start()
        except RuntimeError:
            dial.close()
        return dial

    @contextmanager
    def next_score(self, dial):
        if dial.owner is not self:
            raise ValueError("dial belongs to another client")
        token = self._current.set(dial)
        try:
            yield
        finally:
            self._current.reset(token)
            dial.close()

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        dial = self._current.get()
        if dial is not None:
            self._current.set(None)
            if (
                (host, port) == _ENDPOINT
                and local_address is None
                and socket_options in (None, [], ())
                and (timeout is None or timeout > 0)
            ):
                stream = dial.claim()
                if stream is not None:
                    return stream
            else:
                dial.close()
        return self.base.connect_tcp(
            host, port, timeout=timeout, local_address=local_address, socket_options=socket_options
        )

    def connect_unix_socket(self, *args, **kwargs):
        return self.base.connect_unix_socket(*args, **kwargs)

    def sleep(self, seconds):
        return self.base.sleep(seconds)
