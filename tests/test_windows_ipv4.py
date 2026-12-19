"""Windows interface queries used by office discovery and pre-write checks."""

import ctypes as ct
import socket
import sys
from ctypes import wintypes as wt

import pytest

if sys.platform != "win32":
    pytest.skip("requires the Windows IP Helper API", allow_module_level=True)

from ldm import windows_ipv4 as win  # noqa: E402


def _stub(monkeypatch, *responses):
    calls = []
    replies = iter(responses)

    def query(family, flags, reserved, buf, length):
        assert family == socket.AF_INET and reserved is None
        size = ct.cast(length, ct.POINTER(wt.ULONG)).contents
        assert len(buf) == size.value
        calls.append((flags, size.value))
        code = next(replies)
        if code == 111:
            size.value *= 2
        if code == 87:
            size.value = 0
        return code

    monkeypatch.setattr(win, "_get_adapters", query)
    return calls


def test_each_call_gets_a_fresh_unicast_snapshot(monkeypatch):
    calls = _stub(monkeypatch, 111, 232, 232)
    assert win.active_ipv4() == []
    assert win.active_ipv4() == []
    assert calls == [(0x82E, 15360), (0x82E, 30720), (0x82E, 15360)]


def test_old_api_gets_new_buffer_and_previous_flags(monkeypatch):
    calls = _stub(monkeypatch, 87, 111, 232)
    assert win.active_ipv4() == []
    assert calls == [(0x82E, 15360), (0x2E, 15360), (0x2E, 30720)]


@pytest.mark.parametrize("codes", [(5,), (87, 87), (111, 111, 111)])
def test_api_failures_do_not_return_empty_or_stale_results(monkeypatch, codes):
    calls = _stub(monkeypatch, *codes)
    with pytest.raises(OSError) as error:
        win.active_ipv4()
    assert error.value.winerror == codes[-1]
    assert len(calls) == len(codes)


def test_current_adapter_and_prefix_results_match_previous_flags(monkeypatch):
    # Only compare stable networks. A VPN might change during the three snapshots.
    native = win._get_adapters

    def previous(family, flags, *args):
        return native(family, 0x2E, *args)

    with monkeypatch.context() as patch:
        patch.setattr(win, "_get_adapters", previous)
        before = sorted(win.active_ipv4())
    current = sorted(win.active_ipv4())
    monkeypatch.setattr(win, "_get_adapters", previous)
    after = sorted(win.active_ipv4())
    if before != after:
        pytest.skip("interface change during comparison")
    assert current == before
