import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import observe_lamp_group_updates as observer  # noqa: E402


def test_fragmented_frames_and_multiple_frames_in_one_read():
    partial = bytearray()
    assert list(observer.received_frames(partial, b'{"id":1}\r')) == []
    frames = list(observer.received_frames(partial, b'\n\r\n{"id":2}\r\n{'))
    assert frames == [{"id": 1}, {"id": 2}]
    assert partial == bytearray(b"{")


@pytest.mark.parametrize("packet", [b"123456789", b"123456789\r\n", b"[]\r\n"])
def test_rejects_oversized_or_non_object_frames(monkeypatch, packet):
    monkeypatch.setattr(observer, "MAX_FRAME", 8)
    with pytest.raises(ValueError):
        list(observer.received_frames(bytearray(), packet))


def test_only_named_lamp_boolean_power_events_change_the_snapshot():
    slots = {1: 0, 10: 1}
    records = [
        {"id": 1, "nt": 2, "params": {"p": False}},
        {"id": True, "nt": 2, "params": {"p": True}},
        {"id": 10, "nt": 2, "params": {"p": 0}},
        {"id": 10, "nt": 1, "params": {"p": True}},
        {"id": 99, "nt": 2, "params": {"p": True}},
    ]
    assert observer.power_updates({"nodes": records}, slots) == {}
    push = {"method": "gateway_post.prop", "nodes": records}
    assert observer.power_updates(push, slots) == {0: False}
    records.append(records[0])
    with pytest.raises(ValueError, match="Duplicate"):
        observer.power_updates(push, slots)
