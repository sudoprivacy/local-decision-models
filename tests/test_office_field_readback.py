"""One native write, followed by matching, stale or conflicting mesh reports."""

import importlib.util
import io
import json
import sqlite3
import threading
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location(
    "field_cli", Path(__file__).resolve().parents[1] / "packaging/office-windows/field_cli.py"
)
wrapper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wrapper)
State = namedtuple("State", "power brightness color_temperature")


def test_extra_read_deadline_and_incompatible_reader(monkeypatch):
    from ldm import yeelight_room as wire

    reader = SimpleNamespace(host="synthetic", port=1, timeout=3, _try_ordered_room_reads=False)
    budgets = []

    def replies(host, port, requests, timeout):
        budgets.append(timeout)
        raise wire.GatewayReadInterrupted("gateway_timeout")

    monkeypatch.setattr(wire, "request_replies", replies)
    monkeypatch.setattr(wire, "time", SimpleNamespace(monotonic=lambda: 0.75))
    assert wire.LampReadback.try_before(reader, 42, 1.0) is None
    reader._try_ordered_room_reads = True
    assert wire.LampReadback.try_before(reader, 42, 0.84) is None
    assert budgets == []
    for due in [1.0, 0.91]:
        assert wire.LampReadback.try_before(reader, 42, due) is None
    assert budgets == pytest.approx([0.125, 0.085])
    for due in [1.0, 0.91, 0.79]:
        assert wire.LampReadback.try_before(reader, 42, due, full_slot=True) is None
    assert budgets[2:] == pytest.approx([0.200, 0.110])
    assert reader._try_ordered_room_reads and reader.timeout == 3


def test_extra_read_never_falls_back_after_malformed_inventory(monkeypatch):
    from ldm import yeelight_room as wire

    reader = SimpleNamespace(host="synthetic", port=1, timeout=3)
    monkeypatch.setattr(wire, "request_replies", lambda *_: (
        {"method": "gateway_post.topology", "nodes": []}, {"nodes": "invalid"}))
    with pytest.raises(wire.DomainError, match="gateway_invalid_inventory"):
        wire.LampReadback.try_before(reader, 42, wire.time.monotonic() + 0.25)


@pytest.mark.parametrize("fault", [None, "topology", "node"])
def test_initial_snapshot_uses_only_the_bound_node_and_propagates_errors(fault):
    barrier = threading.Barrier(2, timeout=3)
    calls = []

    def query(method, node_id=None):
        calls.append((method, node_id))
        barrier.wait()
        if fault == ("topology" if node_id is None else "node"):
            raise OSError("gateway read failed")
        return method

    with wrapper.ThreadPoolExecutor(max_workers=1) as pool:
        read = wrapper.InitialLampRead(SimpleNamespace(query=query), 42, pool)
        def sample():
            assert read.query("gateway_get.topology") == "gateway_get.topology"
            assert read.query("gateway_get.node", 42) == "gateway_get.node"
        if fault is None:
            sample()
        else:
            with pytest.raises(OSError, match="gateway read failed"):
                sample()
        with pytest.raises(ValueError):
            read.query("gateway_get.node", 43)
        with pytest.raises(ValueError):
            read.query("gateway_set.prop", 42)
    assert sorted(calls) == [("gateway_get.node", 42), ("gateway_get.topology", None)]


def test_historical_lookup_authenticates_and_matches_trial_to_physical_target(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "state"
    folder.mkdir()
    db = sqlite3.connect(folder / "trials.sqlite")
    db.executescript("""
        CREATE TABLE trials(id TEXT PRIMARY KEY, binding TEXT, phase TEXT);
        CREATE TABLE lamp_bindings(binding TEXT PRIMARY KEY, physical TEXT);
        INSERT INTO lamp_bindings VALUES ('old', 'a'), ('new', 'a'), ('other', 'b');
        INSERT INTO trials VALUES ('closed', 'old', 'manual_closed'), ('later', 'new', 'restored'),
                                  ('elsewhere', 'other', 'manual_closed');
    """)
    db.close()

    def select(directory, token, target):
        assert (directory, token, target) == (tmp_path, "owner", "lamp")
        return SimpleNamespace(physical_key=lambda: "a")

    field = SimpleNamespace(_policy_directory=lambda: tmp_path, _selected_policy=select,
                            _receipt_row=lambda row: dict(row) if row else {})
    for trial, expected in (("closed", "manual_closed"), ("elsewhere", None), ("missing", None)):
        monkeypatch.setattr(wrapper.sys, "stdin", io.StringIO("owner\n"))
        assert wrapper.run(field, ["--target", "lamp", "historical-status", trial]) == 0
        assert json.loads(capsys.readouterr().out).get("phase") == expected


@pytest.mark.parametrize("action", ["apply", "restore"])
@pytest.mark.parametrize("scenario", [
    "immediate", "fast", "subsecond", "one_quarter", "one_half", "one_three_quarters",
    "slow_read", "late", "after_two", "after_three", "unchanged", "other_brightness", "other_kelvin", "no_ack"
])
def test_mesh_response_after_single_write(action, scenario, monkeypatch):
    clock = 0.0
    writes = []
    times = []
    initial = State(action == "restore", 100, 4000)
    expected = initial._replace(power=not initial.power)
    policy = SimpleNamespace(node_id=42)

    def advance(seconds):
        nonlocal clock
        clock += seconds

    def state(reader, policy):
        times.append(clock)
        if not writes:
            return initial
        if scenario == "slow_read":
            # The first field read finishes after the 100 and 250 ms slots.
            if len(times) == 2:
                advance(0.4)
                return initial
            return expected
        ready_at = {
            "immediate": 0, "fast": 0.075, "subsecond": 0.22, "one_quarter": 1.20,
            "one_half": 1.38, "one_three_quarters": 1.64, "late": 2.986,
            "after_two": 2.40, "after_three": 3.44,
        }.get(scenario)
        if ready_at is not None and clock >= ready_at:
            return expected
        if scenario == "other_brightness":
            return expected._replace(brightness=60)
        if scenario == "other_kelvin":
            return expected._replace(color_temperature=3500)
        return initial

    def exchange(host, port, request, timeout):
        writes.append(request)
        return {"result": "error" if scenario == "no_ack" else "ok"}

    field = SimpleNamespace(_state=state, exchange=exchange)

    def main(arguments):
        assert field._state(None, policy) == initial
        field.exchange("fixture", 0, {"method": "gateway_set.prop", "nodes": [
            {"id": 42, "nt": 2, "set": {"p": expected.power}}
        ]}, 1)
        return field._state(None, policy) == expected

    field.main = main
    monkeypatch.setattr(wrapper, "time", SimpleNamespace(monotonic=lambda: clock, sleep=advance))
    assert wrapper.run(field, [action, "--confirm", "local-test"]) is (scenario in {
        "immediate", "fast", "subsecond", "one_quarter", "one_half", "one_three_quarters",
        "slow_read", "late", "after_two", "after_three"
    })
    assert len(writes) == 1 and field.exchange is exchange and field._state is state
    assert times[-1] == {"fast": 0.1, "subsecond": 0.25, "slow_read": 0.5,
                         "one_quarter": 1.25, "one_half": 1.5, "one_three_quarters": 1.75,
                         "late": 3.0, "after_two": 2.5, "after_three": 3.5, "unchanged": 6.0}.get(scenario, 0.0)
    if scenario == "slow_read":
        assert times == [0, 0, 0.5]
    if scenario == "unchanged":
        assert len(times) == 2 + len(wrapper.READBACK_OFFSETS_SECONDS)
