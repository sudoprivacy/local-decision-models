"""Clock boundaries for the offline native MossWork rehearsal."""

from unittest.mock import MagicMock

import office_room_preview_native as native
import pytest


def _worker(monkeypatch, *, wrong_id=False):
    web = MagicMock()
    web.__enter__.return_value = web
    web.wait.return_value = 0
    monkeypatch.setattr(native.subprocess, "Popen", lambda *a, **kw: web)
    time = iter([0, 500_001, 2_000_000, 2_500_001, 5_000_000, 6_000_000, 7_000_000, 8_000_000])
    monkeypatch.setattr(native, "monotonic_ns", lambda: next(time))
    worker = object()
    msg = "**合成房间 · 仅预览**\n\n计划\n\n未操作设备，未创建预约。"

    def exchange(process, packet):
        if process is worker:
            return dict(
                request_id="wrong" if wrong_id and packet["request_id"] == "b" else packet["request_id"],
                synthetic_preview=True,
                executed=False,
                scheduled=False,
                cloud=False,
                message=msg,
            )
        assert process is web
        if isinstance(packet, dict):
            return {"text": msg + "\n\n办公室设备助手"}
        text, mode = packet
        if mode == "turn":
            return {"payload": dict(schema="test", text=text, request_id=text, synthetic_preview=True)}
        return {"text": {"other": "原来的", "cron": "一条简短文字"}[mode]}

    monkeypatch.setattr(native, "_exchange", exchange)
    return worker


def test_timing_uses_local_durations_and_preserves_rounded_total(monkeypatch):
    spans = []
    replies = native.rehearse("unused", _worker(monkeypatch), ["a", "b"], timings=spans)
    assert spans == [(500_001, 1_499_999, 500_001), (1_000_000, 1_000_000, 1_000_000)]
    assert [ms for _, ms in replies] == [3, 3]
    assert native.rehearse("unused", _worker(monkeypatch), ["a", "b"]) == replies


def test_rejected_response_does_not_publish_partial_timings(monkeypatch):
    spans = []
    with pytest.raises(AssertionError):
        native.rehearse("unused", _worker(monkeypatch, wrong_id=True), ["a", "b"], timings=spans)
    assert spans == []


def test_previous_run_cannot_be_mixed_into_timings():
    with pytest.raises(ValueError, match="empty_timing"):
        native.rehearse("unused", None, ["a"], timings=[(1, 2, 3)])
