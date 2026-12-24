"""Check speculative connection ownership without network access."""

import sys
from contextvars import Context
from pathlib import Path
from threading import Event
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import office_score_dial as dial  # noqa: E402

ADDRESS = ("127.0.0.1", 18769)


class Stream:
    def __init__(self):
        self.closed = Event()
        self.readable = False
        self.closes = 0

    def close(self):
        self.closes += 1
        self.closed.set()

    def get_extra_info(self, key):
        assert key == "is_readable"
        if isinstance(self.readable, Exception):
            raise self.readable
        return self.readable


class Base:
    def __init__(self):
        self.cold = []
        self.warm = Stream()
        self.started = Event()
        self.resume = Event()
        self.resume.set()
        self.fail = False

    def connect_tcp(self, *endpoint, **opts):
        if opts == {"timeout": 0.25}:
            assert endpoint == ADDRESS
            self.started.set()
            assert self.resume.wait(3)
            if self.fail:
                raise OSError
            return self.warm
        self.cold.append((endpoint, opts))
        return Stream()


@pytest.fixture
def client():
    return dial.ScoreBackend(Base())


def ready(client):
    # Release the main test only once the worker enters its idle wait.
    ticket = dial._Dial(client)
    waiting = Event()
    wait = ticket._done.wait

    def entered(timeout):
        waiting.set()
        return wait(timeout)

    ticket._done.wait = entered
    dial.Thread(target=ticket._open, daemon=True).start()
    assert waiting.wait(2)
    return ticket


def test_opt_in_one_shot_and_isolated_context(client):
    ticket = ready(client)
    with client.next_score(ticket):
        assert Context().run(client.connect_tcp, *ADDRESS) is not client.base.warm
        assert client.connect_tcp(*ADDRESS, socket_options=[]) is client.base.warm
        assert client.connect_tcp(*ADDRESS) is not client.base.warm
    ticket.close()
    assert ticket.used and len(client.base.cold) == 2
    assert client.base.warm.closes == 0


@pytest.mark.parametrize("cancel", [True, False])
def test_no_wait_for_slow_connect_and_late_stream_discarded(client, cancel):
    client.base.resume.clear()
    ticket = client.start()
    try:
        assert client.base.started.wait(2)
        if cancel:
            ticket.close()
        else:
            with client.next_score(ticket):
                assert client.connect_tcp(*ADDRESS) is not client.base.warm
        assert not ticket.used
    finally:
        client.base.resume.set()
    assert client.base.warm.closed.wait(2)
    assert client.base.warm.closes == 1


@pytest.mark.parametrize(
    "endpoint,opts",
    [
        (("localhost", 18769), {}),
        (("127.0.0.1", 18770), {}),
        (ADDRESS, {"timeout": 0}),
        (ADDRESS, {"local_address": "127.0.0.1"}),
        (ADDRESS, {"socket_options": [(1, 1, 1)]}),
    ],
)
def test_no_substitution_on_other_routes_or_options(client, endpoint, opts):
    ticket = ready(client)
    with client.next_score(ticket):
        assert client.connect_tcp(*endpoint, **opts) is not client.base.warm
        assert client.connect_tcp(*ADDRESS) is not client.base.warm
    assert client.base.warm.closes == 1
    assert client.base.cold[0] == (
        endpoint,
        dict(dict(timeout=None, local_address=None, socket_options=None), **opts),
    )


@pytest.mark.parametrize("signal", [None, True, OSError()])
def test_requires_healthy_stream(client, signal):
    client.base.warm.readable = signal
    with client.next_score(ready(client)):
        assert client.connect_tcp(*ADDRESS) is not client.base.warm
    assert client.base.warm.closes == 1


def test_failed_dial_and_thread_start(client):
    client.base.fail = True
    ticket = client.start()
    assert ticket._done.wait(2)
    with client.next_score(ticket):
        assert client.connect_tcp(*ADDRESS) is not client.base.warm
    with patch.object(dial.Thread, "start", side_effect=RuntimeError):
        with client.next_score(client.start()):
            assert client.connect_tcp(*ADDRESS) is not client.base.warm
    assert len(client.base.cold) == 2


def test_automatic_expiry(client):
    with patch.object(dial, "_TTL", 0.1):
        ticket = client.start()
        assert client.base.warm.closed.wait(2)
    with client.next_score(ticket):
        assert client.connect_tcp(*ADDRESS) is not client.base.warm
    assert client.base.warm.closes == 1


def test_does_not_claim_expired_or_foreign_stream(client):
    ticket = ready(client)
    other = dial.ScoreBackend(Base())
    with pytest.raises(ValueError), other.next_score(ticket):
        pytest.fail()
    ticket._deadline = 0
    with client.next_score(ticket):
        assert client.connect_tcp(*ADDRESS) is not client.base.warm
    assert client.base.warm.closes == 1


def test_abandoned_when_request_not_sent(client):
    ticket = ready(client)
    with pytest.raises(RuntimeError), client.next_score(ticket):
        raise RuntimeError
    assert not ticket.used and client.base.warm.closes == 1
    assert not client.base.cold
