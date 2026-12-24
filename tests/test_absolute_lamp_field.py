"""Exercise the packaged field wrapper with the exact reviewed native release and a fake LAN."""
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import os
import sqlite3
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

from ldm.contracts import DomainError
from ldm.home_mock import MockGateway
from ldm.yeelight_discovery import Discovery, Gateway


def test_adjacent_events_share_the_same_rounded_clock_boundary(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "packaging/office-windows"))
    import field_cli

    # Independently rounding 27.75 ms would put this read before the ACK.
    ack, write = field_cli._sample_offsets(1.0, 1.1527, 1.1626)
    end, duration = field_cli._sample_offsets(1.0, 1.16265, 1.1904)
    assert (ack, write, end, duration) == (163, 10, 190, 27)
    assert end - duration == ack
    # An actual reversal must still be visible to the timing validator.
    end, duration = field_cli._sample_offsets(1.0, 1.1611, 1.1904)
    assert end - duration < ack


@pytest.fixture
def office(tmp_path, monkeypatch, request):
    root = Path(__file__).resolve().parents[1]
    for folder in ("scripts", "plugins/office-lamp", "packaging/office-windows"):
        monkeypatch.syspath_prepend(str(root / folder))
    import field_cli
    from lamp_score_receipt import NAMED_LAMP, lamp_context, sign
    from site_field_process import NAMED_LAMP_RELEASE
    from site_lamp_turn import absolute_lamp_turn, device

    from ldm.yeelight_room import LampReadback, final_lamp_state, reserve_lamp_stream

    archive = os.environ.get("LDM_NAMED_FIELD_ARCHIVE")
    if not archive:
        pytest.skip("Set LDM_NAMED_FIELD_ARCHIVE to exercise the separately delivered field release")
    assert hashlib.sha256(Path(archive).read_bytes()).hexdigest() == NAMED_LAMP_RELEASE
    source = tmp_path / "lamp_control.py"
    with zipfile.ZipFile(archive) as bundle:
        source.write_bytes(bundle.read("ldm/lamp_control.py"))
    spec = importlib.util.spec_from_file_location("ldm.reviewed_field", source)
    field = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(field)
    token = "synthetic-office-owner-token"
    policy_root = tmp_path / "policy"
    (policy_root / "state").mkdir(parents=True)
    gw = Gateway("127.0.0.1", "02:00:00:00:00:01", "synthetic", "1")
    target = dict(gateway_identity=gw.identity, node_id=101, room_id=201)
    policy = dict(**target, physical_target_confirmed=True, manual_recovery_verified=True,
                  owner_token_sha256=hashlib.sha256(token.encode()).hexdigest())
    (policy_root / "policy.private.json").write_text(json.dumps(policy))
    monkeypatch.setattr(field, "_policy_directory", lambda: policy_root)
    monkeypatch.setattr(field, "discover_gateways", lambda: Discovery([gw], 1))
    score_key = tmp_path / "score"
    score_key.write_bytes(b"test-only-scoring-key" * 3)
    cfg = dict(actor="employee", thread="room", target={**target, "product_type": 3}, grant_mode="repeatable",
               lamp_cli=["field", NAMED_LAMP_RELEASE], expires_at=time.time() + 600, environment="fixture",
               web_score_key_file=score_key, grant="test-grant", ledger=str(tmp_path / "site.sqlite"),
               owner_token_file=tmp_path / "owner.key")
    cfg["owner_token_file"].write_text(token)
    with MockGateway() as gateway:
        node = gateway.nodes[0]
        node.update(n="测试灯", roomid=201)
        monkeypatch.setattr(field, "YeelightReader", lambda host: gateway.reader())

        class Monitor:
            config = target
            started = consumed = 0

            def prepare_power_reader(self):
                self.started += 1
                return gateway.reader()

            def consume_power_reader(self, prepared):
                self.consumed += 1
                return prepared

        mode = getattr(request, "param", 0)
        turn_monitor = Monitor()

        def run_native(command, *, input, capture_output, timeout, checked_lamp=None, gateway_probe=None,
                       on_power_ack=None):
            def check_name(reader, policy):
                return field_cli.NamedLampRead(reader, policy, enrollment=cfg, evidence=checked_lamp,
                                                args=command[len(cfg["lamp_cli"]):], active=lambda: turn.active())
            if checked_lamp is not None:
                assert gateway_probe == "test-probe"
            out, trace = io.StringIO(), io.StringIO()
            with monkeypatch.context() as m, contextlib.redirect_stdout(out), contextlib.redirect_stderr(trace):
                m.setattr(sys, "stdin", io.StringIO(input.decode()))
                code = field_cli.run(field, command[len(cfg["lamp_cli"]):], overlap_initial_read=True,
                                     group_enrolled=lambda: cfg["expires_at"] > time.time(),
                                     check_name=check_name if checked_lamp is not None else None,
                                     final_check=final_lamp_state if mode & 2 else None,
                                     final_monitor=turn_monitor if mode & 1 else None,
                                     final_seed=getattr(turn, "final_seed", None),
                                     reserve_stream=reserve_lamp_stream if mode & 4 else None,
                                     after_ack_reader=LampReadback, on_power_ack=getattr(turn, "on_ack", None))
            return subprocess.CompletedProcess(command, code, out.getvalue().encode(), trace.getvalue().encode())

        def call_device(config, *args):
            return device(config, *args, run_command=run_native)

        def read(_config):
            return {"lamps": [dict(name=node["n"], online=node["o"], bound=True, power=node["params"]["p"])]}

        def turn(message, raw, before, action, tamper=False):
            req = dict(actor="employee", thread="room", message=message, text=raw)
            advice = dict(mode="advice", model="home-decision-9b", executed=False, lamp_name="测试灯",
                          power_before=before, model_action=action, inference_ms=11)
            req["advice"] = sign(score_key, advice, lamp_context("employee", "room", message, raw), NAMED_LAMP)
            if tamper:
                req["text"] += "。"
            if getattr(turn, "joint", False):
                from types import SimpleNamespace

                from site_lamp_turn import power_handlers

                identity = SimpleNamespace(enabled=lambda **kw: True,
                                           claim=lambda *a: (gateway.reader(), "test-probe"))
                dispatch, joint = power_handlers(SimpleNamespace(run_command=run_native),
                                                 lambda _: pytest.fail("extra service read"), None,
                                                 identity=identity, message=message, active=turn.active)
                return absolute_lamp_turn(cfg, req, dispatch, turn.active, read=joint)
            return absolute_lamp_turn(cfg, req, call_device, lambda: True, read=read)

        def legacy(action, **kw):
            return field.lamp_command(token, action, **kw)
        legacy.config, legacy.call, legacy.field = cfg, call_device, field
        turn.active = lambda: True
        turn.monitor = turn_monitor
        turn.mode = mode
        yield gateway, turn, legacy, policy_root


@pytest.mark.parametrize("office", [0, 1, 2, 3, 7], indirect=True)
def test_absolute_off_without_prior_message_and_durable_replay(office):
    gw, turn, legacy, _ = office
    gw.nodes[0]["params"]["p"] = True
    req = ("a", "让这盏灯歇会儿", True, "turn_off")
    with pytest.raises(PermissionError):
        turn(*req, tamper=True)
    result = turn(*req)
    assert result["executed"] is result["gateway_ack"] is True and result["power_after"] is False
    assert turn("b", "再点亮它", False, "turn_on")["power_after"] is True
    assert turn(*req) == result and gw.mock_commands_sent == 2
    with sqlite3.connect(legacy.config["ledger"]) as db:
        traces = db.execute("SELECT samples FROM field_readbacks WHERE action='set-power' ORDER BY rowid").fetchall()
    assert len(traces) == 2 and "samples" not in result
    for (raw,), goal in zip(traces, (False, True), strict=True):
        rows = json.loads(raw)
        writes = [i for i, row in enumerate(rows) if row["event"] == "write_reply"]
        assert len(writes) == 1
        sent = writes[0]
        assert sent == 2 and rows[sent]["ack"] is True
        assert all("readback_ms" not in r for r in rows[:sent + 1])
        assert rows[-1]["readback_ms"]["ordered_ms"] >= 0
        assert "readback_ms" not in result
        assert bool(rows[1].get("ordered_stream")) == bool(turn.mode & 2)
        assert "ordered_stream" not in rows[0] and "ordered_stream" not in rows[-1]
        assert ("preconnected" in rows[1]) is (turn.mode == 7)
        assert rows[sent - 1]["power"] is not goal and rows[-1]["power"] is goal
        assert all(0 <= row["read_ms"] <= row["elapsed_ms"] for row in rows if row["event"] == "read")
        for previous, current in zip(rows, rows[1:]):
            duration = current["read_ms" if current["event"] == "read" else "exchange_ms"]
            assert previous["elapsed_ms"] <= current["elapsed_ms"] - duration
    assert gw.nodes[0]["params"]["p"] is True
    assert turn("a", "另一条请求", True, "turn_off")["executed"] is None and gw.mock_commands_sent == 2


def test_archived_exchange_breakdown_stays_in_the_private_ledger(office, monkeypatch):
    from types import ModuleType

    gateway, turn, legacy, _ = office
    archive = ModuleType("ldm.named_wire")
    archive.__package__ = "ldm"
    with zipfile.ZipFile(os.environ["LDM_NAMED_FIELD_ARCHIVE"]) as bundle:
        exec(compile(bundle.read("ldm/yeelight.py"), "ldm/yeelight.py", "exec"), archive.__dict__)
    monkeypatch.setattr(legacy.field, "exchange", archive.exchange)
    gateway.nodes[0]["params"]["p"] = False
    result = turn("c", "开灯", False, "turn_on")
    assert result["gateway_ack"] is result["executed"] is True
    assert "transport_ms" not in json.dumps(result)
    assert legacy.field.exchange is archive.exchange and gateway.mock_commands_sent == 1
    with sqlite3.connect(legacy.config["ledger"]) as db:
        [(raw,)] = db.execute("SELECT samples FROM field_readbacks WHERE action='set-power'").fetchall()
    rows = json.loads(raw)
    [ack] = [row for row in rows if "transport_ms" in row]
    assert ack["event"] == "write_reply" and ack["ack"] is True
    assert sum(ack["transport_ms"].values()) == ack["exchange_ms"]


@pytest.mark.parametrize("observer_disconnected", [True, False])
def test_power_progress_precedes_observation_and_never_replays(office, monkeypatch, observer_disconnected):
    from ldm import yeelight_room

    gateway, turn, _, _ = office
    gateway.nodes[0]["params"]["p"] = False
    events = []
    read = yeelight_room.request_replies

    def observe(*args, **kwargs):
        events.append(("readback", gateway.mock_commands_sent))
        return read(*args, **kwargs)

    def progress():
        events.append(("ack", gateway.mock_commands_sent))
        if observer_disconnected:
            raise BrokenPipeError()

    turn.on_ack = progress
    monkeypatch.setattr(yeelight_room, "request_replies", observe)
    request = ("test-write", "打开测试灯", False, "turn_on")
    assert turn("keep", "不用开灯", False, "keep")["executed"] is False
    with pytest.raises(PermissionError):
        turn(*request, tamper=True)
    assert events == []
    receipt = turn(*request)
    assert receipt["executed"] is True and receipt["power_after"] is True
    assert turn(*request) == receipt
    assert events == [("ack", 1), ("readback", 1)]
    assert gateway.mock_commands_sent == 1


def test_targeted_post_write_reads_keep_full_validation_and_do_not_repeat_writes(office, monkeypatch):
    from ldm import yeelight_room

    gateway, turn, _, _ = office
    gateway.nodes[0]["params"]["p"] = False
    seen = []
    read = yeelight_room.request_replies

    def record(host, port, requests, *args):
        assert [r["method"] for r in requests] == ["gateway_get.topology", "gateway_get.node"]
        seen.append((gateway.mock_commands_sent, requests[1]["params"]["id"]))
        return read(host, port, requests, *args)

    monkeypatch.setattr(yeelight_room, "request_replies", record)
    target = gateway.nodes[0]["id"]
    for i, goal in enumerate((True, False), 1):
        action = "turn_on" if goal else "turn_off"
        request = (str(i), "切换这盏测试灯", not goal, action)
        result = turn(*request)
        assert result["executed"] is result["gateway_ack"] is True
        assert result["power_after"] is goal and turn(*request) == result
        assert gateway.mock_commands_sent == i
    assert seen == [(1, target), (2, target)]


@pytest.mark.parametrize("initial", [True, False])
@pytest.mark.parametrize("scenario", [
    "ready", "stale", "timeout", "refused", "wrong_node", "conflicting_brightness", "conflicting_kelvin",
    "late_wakeup", "overrun", "transient_brightness",
])
def test_bounded_read_uses_native_validation_and_preserves_one_second_poll(office, monkeypatch, initial, scenario):
    from types import SimpleNamespace

    import field_cli

    from ldm import yeelight_room as wire

    gateway, turn, _, _ = office
    node = gateway.nodes[0]
    node["params"]["p"] = initial
    read = wire.request_replies
    clock, samples, notices = 0.0, [], []

    def advance(seconds):
        nonlocal clock
        clock += seconds
        if scenario == "late_wakeup" and round(1000 * clock) == 750:
            clock = 0.941

    def observe(host, port, requests, timeout):
        at = round(1000 * clock)
        samples.append(at)
        assert gateway.mock_commands_sent == 1
        assert requests[1]["params"]["id"] == node["id"]
        if at == 750:
            assert 0 < timeout <= 0.125
            if scenario == "timeout":
                advance(timeout)
                raise wire.GatewayReadInterrupted("gateway_timeout")
            if scenario == "overrun":
                advance(0.26)
                raise wire.GatewayReadInterrupted("gateway_timeout")
            if scenario == "refused":
                raise DomainError("gateway_request_rejected")
        replies = read(host, port, requests, timeout)
        row, = replies[1]["nodes"]
        if at < 750 or (at == 750 and scenario == "stale"):
            row["params"]["p"] = initial
        elif at == 750 and scenario == "wrong_node":
            row["id"] += 1
        elif at == 750 and scenario in ("conflicting_brightness", "transient_brightness"):
            row["params"]["l"] += 1
            if scenario == "conflicting_brightness":
                node["params"]["l"] = row["params"]["l"]
        elif at == 750 and scenario == "conflicting_kelvin":
            row["params"]["ct"] += 1
            node["params"]["ct"] = row["params"]["ct"]
        advance(0.03)
        return replies

    timer = SimpleNamespace(monotonic=lambda: clock, sleep=advance)
    monkeypatch.setattr(field_cli, "time", timer)
    monkeypatch.setattr(wire, "time", timer)
    monkeypatch.setattr(wire, "request_replies", observe)
    turn.on_ack = lambda: notices.append(clock)
    request = ("extra-read", "切换测试灯", initial, "turn_off" if initial else "turn_on")
    receipt = turn(*request)
    assert notices == [0] and gateway.mock_commands_sent == 1
    expected = [0, 100, 250, 500]
    if scenario != "late_wakeup":
        expected.append(750)
    if scenario in ("stale", "timeout", "late_wakeup"):
        expected.append(1000)
    if scenario == "overrun":
        expected.append(1010)
    assert samples[:len(expected)] == expected
    if scenario in ("conflicting_brightness", "conflicting_kelvin", "transient_brightness"):
        # The released executor can perform three further native reads after a
        # mismatch. Check the underlying observations, not just the final status.
        with sqlite3.connect(office[2].config["ledger"]) as db:
            trace = json.loads(db.execute("SELECT samples FROM field_readbacks").fetchone()[0])
        key = "color_temperature_kelvin" if scenario == "conflicting_kelvin" else "brightness_percent"
        assert trace[7][key] != trace[0][key]
        if scenario == "transient_brightness":
            assert len(trace) == 9 and trace[8][key] == trace[0][key]
        else:
            assert len(trace) == 11 and all(r[key] != trace[0][key] for r in trace[7:])
    if scenario in ("refused", "wrong_node", "conflicting_brightness", "conflicting_kelvin"):
        assert receipt["executed"] is not True
    else:
        assert samples == expected
        assert receipt["executed"] is True and receipt["power_after"] is not initial
    assert turn(*request)["executed"] is receipt["executed"]
    assert gateway.mock_commands_sent == 1 and notices == [0]


@pytest.mark.parametrize("fault", ["duplicate", "different_node", "offline", "wrong_room"])
def test_ambiguous_target_read_after_ack_never_confirms_power(office, monkeypatch, fault):
    gateway, turn, _, _ = office
    node = gateway.nodes[0]
    node["params"]["p"] = False
    respond = gateway.respond

    def changed_observation(request):
        reply = respond(request)
        if not gateway.mock_commands_sent:
            return reply
        if request["method"] == "gateway_get.node" and request.get("params") == {"id": node["id"]}:
            rows = reply["nodes"]
            if fault == "duplicate":
                rows.extend(copy.deepcopy(rows))
            if fault == "different_node":
                rows[0]["id"] += 1000
            if fault == "offline":
                rows[0]["o"] = False
        elif request["method"] == "gateway_get.topology" and fault == "wrong_room":
            for row in reply["nodes"]:
                if row["id"] == node["id"]:
                    row["roomid"] += 100
        return reply

    monkeypatch.setattr(gateway, "respond", changed_observation)
    command = ("field-readback", "点亮这盏测试灯", False, "turn_on")
    receipt = turn(*command)
    assert receipt["executed"] is not True
    assert turn(*command)["executed"] is not True and gateway.mock_commands_sent == 1


@pytest.mark.parametrize("fault", ["room", "offline", "power", "kelvin", "brightness", "rejected", "duplicate"])
@pytest.mark.parametrize("office", [0, 1, 2, 3, 7], indirect=True)
def test_last_check_revalidates_and_never_writes_on_change(office, monkeypatch, fault):
    gateway, turn, _, _ = office
    gateway.nodes[0]["params"]["p"] = False
    respond = gateway.respond
    counts = {"gateway_get.node": 0, "gateway_get.topology": 0}

    def reply(request):
        method = request["method"]
        counts[method] += 1
        result = respond(request)
        if counts[method] == 2:
            if method == "gateway_get.topology" and fault == "room":
                result["nodes"][0]["roomid"] += 1
            if method == "gateway_get.node":
                node = result["nodes"][0]
                if fault == "offline":
                    node["o"] = False
                elif fault == "power":
                    node["params"]["p"] = True
                elif fault == "kelvin":
                    node["params"]["ct"] += 100
                elif fault == "brightness":
                    node["params"]["l"] += 10
                elif fault == "rejected":
                    result["error"] = "denied"
                elif fault == "duplicate":
                    result["nodes"].append(copy.deepcopy(node))
        return result

    monkeypatch.setattr(gateway, "respond", reply)
    result = turn("test-check", "打开测试灯", False, "turn_on")
    assert result["executed"] is not True
    assert counts == {"gateway_get.node": 1 if fault == "room" else 2, "gateway_get.topology": 2}
    assert gateway.mock_commands_sent == 0


@pytest.mark.parametrize("office", [1, 3, 7], indirect=True)
def test_probe_is_consumed_once_only_for_a_new_change(office):
    gateway, turn, legacy, _ = office
    original = legacy.field._reader
    gateway.nodes[0]["params"]["p"] = False
    assert turn("idle", "保持熄灭", False, "keep")["status"] == "already_at_state"
    assert turn.monitor.started == turn.monitor.consumed == 0
    command = ("change", "打开测试灯", False, "turn_on")
    result = turn(*command)
    assert result["executed"] is True
    assert turn(*command) == result
    assert turn.monitor.started == turn.monitor.consumed == gateway.mock_commands_sent == 1
    assert legacy.field._reader is original


@pytest.mark.parametrize("office", [3, 7], indirect=True)
@pytest.mark.parametrize("fault", ["discovery", "validate", "expire", "initial"])
def test_probe_failure_or_revocation_never_dispatches_or_leaks(office, monkeypatch, fault):
    gateway, turn, legacy, _ = office
    original = legacy.field._reader
    gateway.nodes[0]["params"]["p"] = False

    def fail(*_):
        raise ValueError("changed identity")

    def expire(reader):
        legacy.config["expires_at"] = 0
        return reader

    if fault == "initial":
        # A failed first snapshot must discard the extra discovery even if it succeeded.
        monkeypatch.setattr(legacy.field, "_state", fail)
    elif fault == "discovery":
        monkeypatch.setattr(turn.monitor, "prepare_power_reader", fail)
    else:
        monkeypatch.setattr(turn.monitor, "consume_power_reader", expire if fault == "expire" else fail)
    result = turn("invalid", "打开测试灯", False, "turn_on")
    assert result["executed"] is not True and gateway.mock_commands_sent == 0
    assert legacy.field._reader is original
    if fault == "initial":
        assert turn.monitor.started == 1 and turn.monitor.consumed == 0


def test_absolute_off_after_five_minutes_uses_current_brightness(office):
    gw, turn, legacy, directory = office
    params = gw.nodes[0]["params"]
    params["p"] = False
    old = legacy("prepare", power=True)["trial_id"]
    assert legacy("apply", confirmation=old)["status"] == "applied"
    with sqlite3.connect(directory / "state/trials.sqlite") as db:
        db.execute("UPDATE trials SET expires=? WHERE id=?", (time.time() - 1, old))
    with pytest.raises(DomainError, match="lamp_confirmation_expired"):
        legacy("restore", confirmation=old)
    assert gw.mock_commands_sent == 1
    params["l"] = 57
    baseline = dict(params)
    result = turn("fresh", "灯现在可以熄了", True, "turn_off")
    assert result["executed"] is result["gateway_ack"] is True
    assert params == {**baseline, "p": False}
    assert gw.mock_commands_sent == 2
    with pytest.raises(DomainError, match="lamp_confirmation_mismatch"):
        legacy("restore", confirmation=old)
    assert gw.mock_commands_sent == 2


def test_change_between_initial_and_final_native_check_prevents_write(office, monkeypatch):
    gateway, turn, _, _ = office
    gateway.nodes[0]["params"]["p"] = False
    respond = gateway.respond
    node_reads = []

    def change_power(request):
        if request["method"] == "gateway_get.node":
            node_reads.append(request["params"]["id"])
            if len(node_reads) == 2:
                gateway.nodes[0]["params"]["p"] = True
        return respond(request)

    monkeypatch.setattr(gateway, "respond", change_power)
    assert turn("changed", "打开测试灯", False, "turn_on")["executed"] is None
    assert node_reads == [101, 101]
    assert gateway.mock_commands_sent == 0


@pytest.mark.parametrize("office", [3], indirect=True)
@pytest.mark.parametrize("initial", [True, False])
@pytest.mark.parametrize("case", ["immediate", "stale", "slow_notice", "slow_read", "drift", "wrong_node"])
def test_joint_polling_keeps_ack_and_original_schedule(office, monkeypatch, initial, case):
    from types import SimpleNamespace

    import field_cli

    from ldm import yeelight_room as wire

    gw, turn, _, _ = office
    gw.nodes[0]["params"]["p"] = initial
    turn.joint = True
    ticks, events = 0, []
    original = wire.request_replies

    def advance(seconds):
        nonlocal ticks
        ticks += round(seconds * 1000)

    def notify():
        events.append(("ack", ticks))
        if case == "slow_notice":
            advance(.36)

    def sample(*args, **kwargs):
        result = original(*args, **kwargs)
        if not gw.mock_commands_sent:
            return result
        events.append(("read", ticks))
        node, = result[1]["nodes"]
        if case in ("stale", "slow_read") and ticks < 750:
            node["params"]["p"] = initial
            if case == "slow_read":
                advance(.39)
        if case == "wrong_node":
            node["id"] += 1
        if case == "drift":
            node["params"]["l"] += 1
            gw.nodes[0]["params"]["l"] = node["params"]["l"]
        return result

    timer = SimpleNamespace(monotonic=lambda: ticks / 1000, sleep=advance)
    monkeypatch.setattr(field_cli, "time", timer)
    monkeypatch.setattr(wire, "time", timer)
    monkeypatch.setattr(wire, "request_replies", sample)
    turn.on_ack = notify
    args = ("joint-poll", "切换测试灯", initial, "turn_off" if initial else "turn_on")
    receipt = turn(*args)
    assert events[:2] == [("ack", 0), ("read", 360 if case == "slow_notice" else 250)]
    if case in ("wrong_node", "drift"):
        assert receipt["executed"] is not True
    else:
        times = {"stale": [250, 500, 750], "slow_read": [250, 750], "slow_notice": [360]}.get(case, [250])
        assert events[1:] == [("read", t) for t in times]
        assert receipt["executed"] is True and receipt["power_after"] is not initial
        assert turn(*args) == receipt
    assert gw.mock_commands_sent == 1 and events.count(("ack", 0)) == 1


@pytest.mark.parametrize("office", [3], indirect=True)
def test_joint_name_and_baseline_do_not_replace_final_or_post_write_reads(office, monkeypatch):
    gw, turn, legacy, _ = office
    turn.joint = True
    events = []
    answer = gw.respond

    def capture(req):
        events.append((req["method"], req.get("params", {}).get("id")))
        return answer(req)

    monkeypatch.setattr(gw, "respond", capture)
    on = ("first", "打开测试灯", False, "turn_on")
    with pytest.raises(PermissionError):
        turn(*on, tamper=True)
    assert not events
    for req in (on, ("second", "关闭测试灯", True, "turn_off")):
        events.clear()
        receipt = turn(*req)
        assert receipt["executed"] is receipt["gateway_ack"] is True
        assert receipt["power_after"] is (not req[2])
        topology = ("gateway_get.topology", None)
        whole, single = ("gateway_get.node", 0), ("gateway_get.node", 101)
        assert len(events) == 7
        assert set(events[:2]) == {topology, whole}
        assert events[2:4] == [topology, single]
        assert events[4][0] == "gateway_set.prop" and set(events[5:]) == {topology, single}
        events.clear()
        assert turn(*req) == receipt
        assert len(events) == 2 and set(events) == {topology, whole}
    assert gw.mock_commands_sent == 2
    with sqlite3.connect(legacy.config["ledger"]) as db:
        assert all(json.loads(r[0])[0]["joint_name"] for r in db.execute("SELECT samples FROM field_readbacks"))
    gw.nodes[0]["n"] = "换名"
    with pytest.raises(PermissionError):
        turn(*on)
    assert gw.mock_commands_sent == 2


@pytest.mark.parametrize("office", [3], indirect=True)
@pytest.mark.parametrize("change", ["renamed", "duplicate", "offline", "room", "power", "l", "ct", "revoke", "rotate"])
def test_joint_observation_fails_closed_on_drift(office, monkeypatch, change):
    gw, turn, legacy, _ = office
    turn.joint = True
    node = gw.nodes[0]
    if change == "renamed":
        node["n"] = "其他灯"
    if change == "duplicate":
        gw.nodes[1]["n"] = node["n"]
    if change == "offline":
        node["o"] = False
    if change == "room":
        node["roomid"] += 1
    answer = gw.respond
    reads = []

    def drift(req):
        if req["method"] == "gateway_get.node":
            ident = req["params"]["id"]
            reads.append(ident)
            if ident == 101:
                if change == "power":
                    node["params"]["p"] = True
                if change in ("l", "ct"):
                    node["params"][change] += 1
            if change == "revoke":
                turn.active = lambda: False
            if change == "rotate":
                legacy.config["web_score_key_file"].write_bytes(b"b" * 40)
        return answer(req)

    monkeypatch.setattr(gw, "respond", drift)
    try:
        assert turn("one", "打开测试灯", False, "turn_on")["executed"] is not True
    except PermissionError:
        pass
    assert reads == ([0, 101] if change in ("power", "ct", "l") else [0])
    assert gw.mock_commands_sent == 0


def test_pending_native_write_cannot_be_superseded(office):
    gw, turn, legacy, directory = office
    gw.nodes[0]["params"]["p"] = True
    trial = legacy("prepare", power=False)["trial_id"]
    with sqlite3.connect(directory / "state/trials.sqlite") as db:
        db.execute("UPDATE trials SET phase='applying', attempts=1 WHERE id=?", (trial,))
    assert turn("test", "请熄灯", True, "turn_off")["executed"] is None
    assert gw.nodes[0]["params"]["p"] is True and gw.mock_commands_sent == 0

def test_regular_open_after_absolute_off_still_supports_undo(office):
    from site_lamp_turn import RESTORE_REQUEST, run_turn
    gw, turn, legacy, _ = office
    gw.nodes[0]["params"]["p"] = False
    def request(message, raw, **extra):
        return run_turn(legacy.config, dict(actor="employee", thread="room", message=message, text=raw, **extra),
                        legacy.call, lambda *_: {"model_action":"turn_on", "inference_ms":4})
    assert request("old", "打开办公室演示灯")["status"] == "applied"
    assert turn("off", "把它熄掉吧", True, "turn_off")["power_after"] is False
    assert request("undo-old", RESTORE_REQUEST, restore_for="old")["status"] == "restore_unmatched"
    assert request("fresh", "打开办公室演示灯")["restore_ref"] == "fresh"
    assert request("undo-fresh", RESTORE_REQUEST, restore_for="fresh")["status"] == "restored"
    assert gw.nodes[0]["params"]["p"] is False and gw.mock_commands_sent == 4


@pytest.fixture
def lamp_group(office, monkeypatch):
    from lamp_score_receipt import ROOM_LAMP_GOALS, ROOM_LAMP_GROUP, request_digest, sign
    from site_lamp_status import named_lamps
    from site_lamp_turn import absolute_lamp_group_turn
    gw, _, legacy, directory = office
    config = legacy.config
    raw_policy = json.loads((directory / "policy.private.json").read_bytes())
    handles = [None]
    config["additional_lamps"] = {}
    for i in range(1, 4):
        node = copy.deepcopy(gw.nodes[0])
        node.update(id=110 + i, n=f"测试灯{i}")
        gw.nodes.append(node)
        policy = {**raw_policy, "node_id": node["id"]}
        handle = legacy.field.LampPolicy(**policy).physical_key()
        folder = directory / "targets" / handle
        folder.mkdir(parents=True)
        (folder / "policy.private.json").write_text(json.dumps(policy))
        config["additional_lamps"][handle] = {**config["target"], "node_id": node["id"]}
        handles.append(handle)
    lamps = [n for n in gw.nodes if n["pt"] == 3]
    def payload(message, goal):
        text = "请把房间的灯都点亮" if goal else "现在把房间里的灯都关掉"
        members = [{"name": n["n"], "handle": h, "before": n["params"]["p"],
                    "message": "group-" + hashlib.sha256(f"{message}/{i}".encode()).hexdigest()}
                   for i, (n, h) in enumerate(zip(lamps, handles))]
        advice = dict(mode="advice", model="home-decision-9b", executed=False, inference_ms=12,
                      model_action="turn_on" if goal else "turn_off", members=members)
        domain = ROOM_LAMP_GROUP
        if isinstance(goal, list):
            domain = ROOM_LAMP_GOALS
            advice["model_action"] = "set_member_power"
            for member, value in zip(members, goal, strict=True):
                member["goal"] = value
            text = "，".join(("打开" if m["goal"] else "关闭") + m["name"] for m in members)
        return dict(actor="employee", thread="room", message=message, text=text,
                    advice=sign(config["web_score_key_file"], advice, request_digest("employee", "room", message, text),
                                domain))
    def send(request):
        return absolute_lamp_group_turn(config, request, legacy.call, lambda: True,
                                       read=lambda c: named_lamps(c, reader=gw.reader()))
    import field_cli
    monkeypatch.setattr(field_cli, "READBACK_OFFSETS_SECONDS", (0.005, 0.01))
    return gw, lamps, payload, send, legacy, directory


def test_verified_group_closures_commit_together_and_replay_without_resend(lamp_group, monkeypatch):
    import site_lamp_turn as site

    gw, lamps, payload, send, legacy, _ = lamp_group
    assert send(payload("open", True))["status"] == "verified"
    request = payload("close", False)
    commits = []
    connect = sqlite3.connect

    def instrument(path, *args, **kwargs):
        db = connect(path, *args, **kwargs)
        if str(path) == str(legacy.config["ledger"]):
            db.set_trace_callback(commits.append)
        return db

    monkeypatch.setattr(site.sqlite3, "connect", instrument)
    result = send(request)
    assert result["status"] == "verified" and len(result["members"]) == len(lamps) == 4
    assert commits.count("COMMIT") == 1
    assert sum("INSERT OR IGNORE INTO absolute_closures" in s for s in commits) == 4
    assert send(request) == result and gw.mock_commands_sent == 2
    with contextlib.closing(connect(legacy.config["ledger"])) as db:
        closed = db.execute("SELECT trial, message FROM absolute_closures").fetchall()
    assert len(closed) == len(set(k for k, _ in closed)) == 4
    assert {m for _, m in closed} == {m["message"] for m in request["advice"]["members"]}


@pytest.mark.parametrize("fault", ["bad_member", "unmatched", "no_ack"])
def test_group_never_closes_unconfirmed_trials(lamp_group, monkeypatch, fault):
    import site_lamp_turn as site

    gw, _, payload, send, legacy, _ = lamp_group
    assert send(payload("open", True))["status"] == "verified"
    call = legacy.call

    def changed(*args):
        response = call(*args)
        if fault == "bad_member":
            response["members"][-1]["message"] = "wrong"
        if fault == "unmatched":
            response["members"][-1]["readback_matched"] = False
        if fault == "no_ack":
            response["packet_acknowledged"] = False
        return response

    monkeypatch.setattr(legacy, "call", changed)
    request = payload("close", False)
    result = send(request)
    assert result["status"] in {"pending_reconciliation", "requires_review"}
    with contextlib.closing(sqlite3.connect(legacy.config["ledger"])) as db:
        site.create_supersession_table(db)
        closed = db.execute("SELECT message FROM absolute_closures").fetchall()
    assert {m for m, in closed} == (
        {m["message"] for m in request["advice"]["members"][:-1]} if fault == "unmatched" else set()
    )
    assert gw.mock_commands_sent == 2


def test_group_closure_failure_is_atomic_and_recovers_from_native_receipt(lamp_group):
    import site_lamp_turn as site

    gw, _, payload, send, legacy, _ = lamp_group
    assert send(payload("open", True))["status"] == "verified"
    request = payload("close", False)
    with contextlib.closing(sqlite3.connect(legacy.config["ledger"])) as db:
        site.create_supersession_table(db)
        db.execute("CREATE TRIGGER fail BEFORE INSERT ON absolute_closures "
                   "WHEN (SELECT count(*) FROM absolute_closures) = 3 "
                   "BEGIN SELECT RAISE(ABORT, 'fourth member'); END")
        with pytest.raises(sqlite3.IntegrityError, match="fourth member"):
            send(request)
        assert db.execute("SELECT count(*) FROM absolute_closures").fetchone() == (0,)
        assert gw.mock_commands_sent == 2
        db.execute("DROP TRIGGER fail")
        assert send(request)["status"] == "verified"
        assert db.execute("SELECT count(*) FROM absolute_closures").fetchone() == (4,)
        assert gw.mock_commands_sent == 2


def test_group_progress_is_once_per_packet_even_if_consumer_disconnects(office, lamp_group, monkeypatch):
    gw, lamps, payload, send, _, _ = lamp_group
    sequence = []
    respond = gw.respond

    def trace(frame):
        sequence.append(frame["method"])
        return respond(frame)

    def disconnect():
        sequence.append("progress")
        raise BrokenPipeError

    monkeypatch.setattr(gw, "respond", trace)
    office[1].on_ack = disconnect
    first = payload("open", True)
    assert send(first)["status"] == "verified"
    assert sequence.index("progress") == sequence.index("gateway_set.prop") + 1
    assert len(sequence) > sequence.index("progress") + 1
    assert all(n["params"]["p"] for n in lamps)
    send(first)
    assert send(payload("unchanged", True))["packet_acknowledged"] is None
    assert sequence.count("progress") == gw.mock_commands_sent == 1


def test_group_one_packet_mixed_states_repeat_and_restore(lamp_group, monkeypatch):
    gw, lamps, payload, send, legacy, directory = lamp_group
    lamps[0]["params"]["p"] = True
    frames = []
    respond = gw.respond

    def capture(frame):
        if frame["method"] == "gateway_set.prop":
            frames.append(copy.deepcopy(frame["nodes"]))
        return respond(frame)

    monkeypatch.setattr(gw, "respond", capture)
    start = [dict(n["params"]) for n in lamps]
    request = payload("open", True)
    result = send(request)
    assert result["status"] == "verified" and result["packet_acknowledged"] is True
    assert [m["executed"] for m in result["members"]] == [False, True, True, True]
    assert [n["params"] for n in lamps] == [{**s, "p": True} for s in start]
    assert send(request) == result and gw.mock_commands_sent == 1
    same = send(payload("open-again", True))
    assert same["packet_acknowledged"] is None and all(not m["executed"] for m in same["members"])
    assert gw.mock_commands_sent == 1
    # The original primary was already on. Restore precisely the other three.
    reverse = payload("restore", False)
    from lamp_score_receipt import ROOM_LAMP_GROUP, request_digest, sign
    a = reverse["advice"]
    fields = {k: v for k, v in a.items() if k not in ("receipt_context", "issued_at", "signature")}
    fields["members"] = fields["members"][1:]
    reverse["advice"] = sign(legacy.config["web_score_key_file"], fields,
                             request_digest("employee", "room", "restore", reverse["text"]), ROOM_LAMP_GROUP)
    assert send(reverse)["status"] == "verified"
    assert gw.mock_commands_sent == 2 and [n["params"] for n in lamps] == start
    for frame, goal in zip(frames, (True, False), strict=True):
        assert frame == [{"id": lamp["id"], "nt": 2, "set": {"p": goal}}
                         for lamp in lamps[1:]]
    with sqlite3.connect(directory / "state/trials.sqlite") as db:
        assert db.execute("SELECT sum(attempts) FROM trials").fetchone()[0] == 6
        timings = [json.loads(row[0])["timing"] for row in
                   db.execute("SELECT receipt FROM lamp_power_groups ORDER BY rowid")]
    assert timings[1] == {}
    for timing in (timings[0], timings[2]):
        assert timing["before_send_ms"] >= 0 and timing["packet_roundtrip_ms"] >= 0
        assert 0 <= timing["first_changed_member_ms"] <= timing["all_members_ms"]
        assert timing["observation_attempts"] >= 1


@pytest.mark.parametrize("reset", ["fast", "incomplete", "new_set", "lost_ack"])
def test_group_poll_cadence_only_skips_early_reads_after_two_slow_successes(lamp_group, reset):
    from group_lamp_power import GroupPollCadence

    cadence = GroupPollCadence()
    key = frozenset(("a", "b"))
    offsets = (0.1, 0.25, 0.5, 1, 4, 5, 6)
    full = (0, *offsets)
    for _ in range(2):
        assert cadence.schedule(key, offsets, True) == full
        cadence.observe({"first_changed_member_ms": 500, "all_members_ms": 1500})
    assert cadence.schedule(key, offsets, True) == (0.25, 0.5, 1, 4, 5, 6)
    assert cadence.schedule(key, (0.01,), True) == (0, 0.01)
    if reset == "lost_ack":
        assert cadence.schedule(key, offsets, False) == full
    elif reset == "new_set":
        assert cadence.schedule(frozenset(("a", "c")), offsets, True) == full
    elif reset == "incomplete":
        cadence.observe({"first_changed_member_ms": 1500})
    else:
        cadence.observe({"first_changed_member_ms": 499, "all_members_ms": 2100})
    assert cadence.schedule(key, offsets, True) == full


@pytest.mark.parametrize("sequence,first_start,last_old,all_start,last_incomplete", [
    (("old", "partial", "partial", "new"), 250, (0, 20), 750, (500, 520)),
    (("new",), 0, None, 0, None),
    (("old", "new"), 250, (0, 20), 250, (0, 20)),
    (("old", "timeout", "new"), 500, None, 500, None),
    (("old", "drift", "new"), 250, None, 500, None),
    (("old", "timeout", "old", "new"), 750, (500, 520), 750, (500, 520)),
    (("slow", "new"), 500, (0, 320), 500, (0, 320)),
    (("partial", "old", "partial"), 0, None, None, None),
])
def test_group_observation_intervals_use_adjacent_complete_samples(
        lamp_group, monkeypatch, sequence, first_start, last_old, all_start, last_incomplete):
    import field_cli
    import group_lamp_power as group

    gw, lamps, payload, send, _, directory = lamp_group
    lamps[-1]["params"]["p"] = True  # Already correct. Never count this as the first change.
    offsets = [0.25 * i for i in range(1, len(sequence) + int(sequence[0] == "slow"))]
    monkeypatch.setattr(field_cli, "READBACK_OFFSETS_SECONDS", tuple(offsets))

    class Clock:
        now = 0

        def monotonic(self):
            return self.now

        def sleep(self, delay):
            self.now += delay

    clock = Clock()
    monkeypatch.setattr(group, "time", clock)
    observe = group._observe
    reads = []

    def sample(*args, **kwargs):
        current = observe(*args, **kwargs)
        if not kwargs.get("after_write"):
            return current
        kind = sequence[len(reads)]
        reads.append(kind)
        clock.sleep(0.32 if kind == "slow" else 0.02)
        if kind == "timeout":
            raise TimeoutError
        if kind in {"old", "partial", "slow"}:
            for i in range(int(kind == "partial"), len(current) - 1):
                current[i] = current[i].model_copy(update={"power": False})
        if kind == "drift":
            current[-1] = current[-1].model_copy(update={"color_temperature": 3901})
        return current

    monkeypatch.setattr(group, "_observe", sample)
    request = payload("window", True)
    result = send(request)
    assert result["status"] == ("verified" if sequence[-1] == "new" else "requires_review")
    assert send(request) == result and gw.mock_commands_sent == 1 and tuple(reads) == sequence
    with sqlite3.connect(directory / "state/trials.sqlite") as db:
        receipt, = db.execute("SELECT receipt FROM lamp_power_groups").fetchone()
    t = json.loads(receipt)["timing"]
    assert t["observation_attempts"] == len(sequence)
    assert t["read_total_ms"] == len(sequence) * 20 + 300 * sequence.count("slow")
    assert t["longest_read_ms"] == (320 if "slow" in sequence else 20)
    assert t.get("inconclusive_reads", 0) == sum(k in {"timeout", "drift"} for k in sequence)
    assert t.get("skipped_poll_slots", 0) == int(sequence[0] == "slow")
    assert t["first_changed_member_start_ms"] == first_start
    assert t["first_changed_member_ms"] == first_start + 20
    if all_start is None:
        assert "all_members_start_ms" not in t and "all_members_ms" not in t
    else:
        assert t["all_members_start_ms"] == all_start and t["all_members_ms"] == all_start + 20
    for key, expected in (("last_unchanged", last_old), ("last_incomplete", last_incomplete)):
        if expected is None:
            assert key + "_start_ms" not in t and key + "_end_ms" not in t
        else:
            assert (t[key + "_start_ms"], t[key + "_end_ms"]) == expected


def test_group_accounts_for_split_after_interruption_even_if_first_fallback_fails(lamp_group, monkeypatch):
    import group_lamp_power as group

    gw, _, payload, send, _, directory = lamp_group
    original = group._observe
    attempts = []

    def sample(field, reader, *args, **kwargs):
        if kwargs.get("after_write"):
            attempts.append(True)
            if len(attempts) == 1:
                reader._try_ordered_room_reads = False
                raise TimeoutError
        return original(field, reader, *args, **kwargs)

    monkeypatch.setattr(group, "_observe", sample)
    request = payload("split-after-interruption", True)
    result = send(request)
    assert result["status"] == "verified"
    assert send(request) == result and gw.mock_commands_sent == 1 and len(attempts) == 2
    with sqlite3.connect(directory / "state/trials.sqlite") as db:
        receipt, = db.execute("SELECT receipt FROM lamp_power_groups").fetchone()
    timing = json.loads(receipt)["timing"]
    assert timing["split_reads"] == 2 and timing["inconclusive_reads"] == 1
    assert 0 <= timing["switch_to_split_ms"] <= timing["longest_read_ms"] <= timing["read_total_ms"]
    assert "last_incomplete_start_ms" not in timing


def test_ordered_room_reads_run_only_after_the_single_group_packet(lamp_group, monkeypatch):
    import group_lamp_power

    gw, _, payload, send, _, _ = lamp_group
    writes_seen = []
    read_room = group_lamp_power.read_room_after_write

    def observe(reader, **kwargs):
        writes_seen.append(gw.mock_commands_sent)
        return read_room(reader, **kwargs)

    monkeypatch.setattr(group_lamp_power, "read_room_after_write", observe)
    request = payload("ordered-read", True)
    first = send(request)
    assert first["status"] == "verified" and writes_seen == [1]
    assert send(request) == first and writes_seen == [1] and gw.mock_commands_sent == 1


def test_group_mixed_goals_one_packet_replay_and_restore(lamp_group, monkeypatch):
    gw, lamps, payload, send, _, _ = lamp_group
    original = [False, True, False, True]
    goals = [True, False, False, True]
    for lamp, state in zip(lamps, original, strict=True):
        lamp["params"]["p"] = state
    baseline = [dict(lamp["params"]) for lamp in lamps]
    frames = []
    respond = gw.respond

    def capture(frame):
        if frame["method"] == "gateway_set.prop":
            frames.append(frame["nodes"])
        return respond(frame)

    monkeypatch.setattr(gw, "respond", capture)
    for message, desired in (("mixed", goals), ("restore", original)):
        request = payload(message, desired)
        receipt = send(request)
        assert receipt["status"] == "verified" and receipt["packet_acknowledged"] is True
        assert [m["power_after"] for m in receipt["members"]] == desired
        assert [m["executed"] for m in receipt["members"]] == [True, True, False, False]
        assert [m["model_action"] for m in receipt["members"]] == [
            "turn_on" if desired[0] else "turn_off", "turn_on" if desired[1] else "turn_off", "keep", "keep"
        ]
        assert [n["params"] for n in lamps] == [{**s, "p": g} for s, g in zip(baseline, desired, strict=True)]
        assert frames[-1] == [{"id": lamp["id"], "nt": 2, "set": {"p": goal}}
                              for lamp, goal in zip(lamps[:2], desired[:2], strict=True)]
        assert send(request) == receipt
    assert len(frames) == gw.mock_commands_sent == 2


@pytest.mark.parametrize("fault", ["bad_signature", "uniform_domain", "mixed_domain", "missing", "integer", "same"])
def test_invalid_per_member_goals_do_not_dispatch(lamp_group, fault):
    from lamp_score_receipt import ROOM_LAMP_GOALS, ROOM_LAMP_GROUP, sign

    gw, _, payload, send, legacy, _ = lamp_group
    req = payload("mixed", [False, True, False, True] if fault != "mixed_domain" else True)
    data = req["advice"]
    if fault == "bad_signature":
        data["members"][0]["goal"] = True
    else:
        fields = {k: v for k, v in data.items() if k not in ("receipt_context", "issued_at", "signature")}
        if fault == "missing":
            del fields["members"][0]["goal"]
        if fault == "integer":
            fields["members"][0]["goal"] = 0
        if fault == "same":
            for m in fields["members"]:
                m["goal"] = False
        domain = ROOM_LAMP_GROUP if fault == "uniform_domain" else ROOM_LAMP_GOALS
        req["advice"] = sign(legacy.config["web_score_key_file"], fields, data["receipt_context"], domain)
    with pytest.raises(PermissionError, match="Invalid group decision"):
        send(req)
    assert gw.mock_commands_sent == 0


def test_changed_member_goal_cannot_reuse_group_id(lamp_group):
    gw, lamps, payload, send, _, _ = lamp_group
    request = payload("same-message", [True, False, True, False])
    assert send(request)["status"] == "verified"
    after = [dict(n["params"]) for n in lamps]
    changed = payload("same-message", [False, True, True, False])
    assert send(changed)["executed"] is None
    assert gw.mock_commands_sent == 1 and [n["params"] for n in lamps] == after
    assert send(request)["status"] == "verified" and gw.mock_commands_sent == 1


def test_mixed_group_partial_receipt_replay(lamp_group, monkeypatch):
    gw, lamps, payload, send, _, _ = lamp_group
    for lamp, value in zip(lamps, [True, False, True, False], strict=True):
        lamp["params"]["p"] = value
    respond = gw.respond

    def apply_part(frame):
        answer = respond(frame)
        if frame["method"] == "gateway_set.prop":
            lamps[0]["params"]["p"] = True
        return answer

    monkeypatch.setattr(gw, "respond", apply_part)
    request = payload("partial", [False, True, True, False])
    reply = send(request)
    assert reply["status"] == "requires_review" and reply["packet_acknowledged"] is True
    assert [row["executed"] for row in reply["members"]] == [None, True, False, False]
    assert send(request) == reply and gw.mock_commands_sent == 1


def test_group_timing_counts_only_members_that_changed(lamp_group, monkeypatch):
    gw, lamps, payload, send, _, directory = lamp_group
    for lamp in lamps[:-1]:
        lamp["params"]["p"] = True
    respond = gw.respond

    def keep_previous(frame):
        result = respond(frame)
        if frame["method"] == "gateway_set.prop":
            lamps[-1]["params"]["p"] = False
        return result

    monkeypatch.setattr(gw, "respond", keep_previous)
    request = payload("one-pending", True)
    reply = send(request)
    assert reply["packet_acknowledged"] is True and reply["status"] == "requires_review"
    assert send(request) == reply and gw.mock_commands_sent == 1
    with sqlite3.connect(directory / "state/trials.sqlite") as db:
        stored, = db.execute("SELECT receipt FROM lamp_power_groups").fetchone()
    timing = json.loads(stored)["timing"]
    assert timing["observation_attempts"] >= 1
    assert "first_changed_member_ms" not in timing and "all_members_ms" not in timing


def test_lost_group_ack_never_emits_progress(office, lamp_group, monkeypatch):
    gw, _, payload, send, legacy, _ = lamp_group
    notifications = []
    office[1].on_ack = lambda: notifications.append(True)
    exchange = legacy.field.exchange

    def lose_ack(host, port, frame, timeout):
        exchange(host, port, frame, timeout)
        raise legacy.field.DomainError("gateway_timeout")

    monkeypatch.setattr(legacy.field, "exchange", lose_ack)
    request = payload("lost", True)
    result = send(request)
    assert result["status"] == "requires_review"
    assert send(request) == result and gw.mock_commands_sent == 1
    assert not notifications


@pytest.mark.parametrize("problem", ["mixed_room", "tampered", "revoked", "stale", "partial", "lost_ack", "changed_kelvin"])
def test_group_failure_and_no_resend(lamp_group, monkeypatch, problem):
    gw, lamps, payload, send, legacy, directory = lamp_group
    request = payload("open", True)
    respond = gw.respond
    if problem == "mixed_room":
        target = next(iter(legacy.config["additional_lamps"].values()))
        target["room_id"] += 1
    elif problem == "tampered":
        request["advice"]["members"].pop()
    elif problem == "revoked":
        next((directory / "targets").glob("*/policy.private.json")).unlink()
    elif problem == "stale":
        lamps[2]["params"]["p"] = True
    elif problem == "lost_ack":
        exchange = legacy.field.exchange
        def lose_ack(host, port, frame, timeout):
            exchange(host, port, frame, timeout)
            raise legacy.field.DomainError("gateway_timeout")
        monkeypatch.setattr(legacy.field, "exchange", lose_ack)
    else:
        def partial_apply(frame):
            result = respond(frame)
            if frame["method"] == "gateway_set.prop":
                if problem == "partial":
                    lamps[-1]["params"]["p"] = False
                else:
                    lamps[-1]["params"]["ct"] += 1
            return result
        monkeypatch.setattr(gw, "respond", partial_apply)
    if problem in ("mixed_room", "tampered"):
        with pytest.raises(PermissionError):
            send(request)
    elif problem in ("revoked", "stale"):
        assert send(request)["executed"] is None
    else:
        result = send(request)
        assert result["status"] == "requires_review"
        expected = [None] * 4 if problem == "lost_ack" else [True, True, True, None]
        assert [s["executed"] for s in result["members"]] == expected
        assert send(request) == result and gw.mock_commands_sent == 1
        with sqlite3.connect(directory / "state/trials.sqlite") as db:
            assert db.execute("SELECT sum(attempts) FROM trials").fetchone()[0] == 4
        return
    assert gw.mock_commands_sent == 0


def test_prior_mismatch_rolls_back_all_reservations_and_identifies_only_that_lamp(lamp_group, monkeypatch):
    gw, lamps, payload, send, _, directory = lamp_group
    respond = gw.respond

    def partial(frame):
        reply = respond(frame)
        if frame["method"] == "gateway_set.prop":
            lamps[-1]["params"]["p"] = False
        return reply

    monkeypatch.setattr(gw, "respond", partial)
    first = send(payload("before", True))
    assert first["status"] == "requires_review" and gw.mock_commands_sent == 1
    monkeypatch.setattr(gw, "respond", respond)
    request = payload("later", False)
    with sqlite3.connect(directory / "state/trials.sqlite") as db:
        def records():
            return [db.execute("SELECT * FROM " + name + " ORDER BY rowid").fetchall()
                    for name in ("trials", "lamp_power_groups", "absolute_power_messages")]
        baseline = records()
        for _ in range(2):
            assert send(request) == dict(message="later", status="previous_power_unresolved",
                                         blocked_member=request["advice"]["members"][-1]["message"], executed=False)
            assert records() == baseline
            assert [n["params"]["p"] for n in lamps] == [True, True, True, False]
            assert gw.mock_commands_sent == 1


def test_group_abandoned_after_dispatch_is_not_repeated(lamp_group, monkeypatch):
    gw, lamps, payload, send, legacy, directory = lamp_group
    request = payload("crash", True)
    with monkeypatch.context() as m:
        exchange = legacy.field.exchange
        def interrupted(*args):
            exchange(*args)
            raise KeyboardInterrupt()
        m.setattr(legacy.field, "exchange", interrupted)
        with pytest.raises(KeyboardInterrupt):
            send(request)
    assert all(lamp["params"]["p"] for lamp in lamps)
    assert send(request)["executed"] is None and gw.mock_commands_sent == 1
    assert send(payload("new", False))["executed"] is None and gw.mock_commands_sent == 1
    with sqlite3.connect(directory / "state/trials.sqlite") as db:
        assert db.execute("SELECT count(*) FROM trials WHERE phase='applying' AND attempts=1").fetchone()[0] == 4


def test_group_locked_recheck_rolls_back_all_reservations(lamp_group, monkeypatch):
    gw, lamps, payload, send, _, directory = lamp_group
    request = payload("interleaved", True)
    respond = gw.respond
    observations = []
    def changed(frame):
        # First request verifies display names, then initial states, then all pre-write states.
        if frame["method"] == "gateway_get.node":
            observations.append(1)
            if len(observations) == 3:
                lamps[2]["params"]["l"] += 1
        return respond(frame)
    monkeypatch.setattr(gw, "respond", changed)
    assert send(request)["executed"] is None and len(observations) == 3 and gw.mock_commands_sent == 0
    with sqlite3.connect(directory / "state/trials.sqlite") as db:
        assert db.execute("SELECT count(*) FROM lamp_power_groups").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM trials").fetchone()[0] == 0


@pytest.mark.parametrize("goals", [True, [True, False, False, True]], ids=["uniform", "per_member"])
def test_group_http_body_and_authentication(lamp_group, tmp_path, goals):
    import http.client
    import threading
    from http.server import ThreadingHTTPServer

    from site_lamp_status import named_lamps
    from site_lamp_turn import Handler

    gw, lamps, payload, _, legacy, _ = lamp_group
    lamps[1]["params"]["p"] = True
    cfg = json.loads(json.dumps(legacy.config, default=str))
    config_file = tmp_path / "turn.json"
    config_file.write_text(json.dumps(cfg))
    data = json.dumps(payload("http-command", goals)).encode()
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.config_path, server.enrollment, server.environment = config_file, cfg, "fixture"
        server.auth, server.stop_directory, server.call_device = b"Bearer test-only", None, legacy.call
        server.read_named_lamps = lambda target: named_lamps(target, reader=gw.reader())
        worker = threading.Thread(target=server.serve_forever)
        worker.start()
        try:
            def post(body, auth):
                with contextlib.closing(http.client.HTTPConnection(*server.server_address, timeout=4)) as conn:
                    conn.request("POST", "/absolute-lamp-group", body, {"Authorization": auth, "Content-Type": "application/json"})
                    resp = conn.getresponse()
                    return resp.status, resp.read()
            assert post(data, "Bearer incorrect")[0] == 403 and gw.mock_commands_sent == 0
            assert post(b" " * 16385, "Bearer test-only")[0] == 400 and gw.mock_commands_sent == 0
            code, raw = post(data, "Bearer test-only")
            assert code == 200 and json.loads(raw)["status"] == "verified"
            expected = goals if isinstance(goals, list) else [goals] * len(lamps)
            assert [n["params"]["p"] for n in lamps] == expected
            assert post(data, "Bearer test-only") == (code, raw) and gw.mock_commands_sent == 1
        finally:
            server.shutdown()
            worker.join(timeout=2)


@pytest.mark.parametrize("index", [0, 3])
def test_late_group_observation_preserves_replay_and_allows_fresh_request(lamp_group, monkeypatch, index):
    from reconcile_late_group import digest, reconcile
    gw, lamps, payload, send, legacy, directory = lamp_group
    request = payload("slow", True)
    handle = request["advice"]["members"][index]["handle"]
    respond = gw.respond

    def slow(frame):
        reply = respond(frame)
        if frame["method"] == "gateway_set.prop":
            lamps[index]["params"]["p"] = False
        return reply

    with monkeypatch.context() as m:
        m.setattr(gw, "respond", slow)
        first = send(request)
    assert first["status"] == "requires_review" and gw.mock_commands_sent == 1
    with sqlite3.connect(directory / "state/trials.sqlite") as db:
        def receipts():
            return [db.execute("SELECT * FROM " + name + " ORDER BY rowid").fetchall()
                    for name in ("lamp_power_groups", "absolute_power_messages")]
        prior = receipts()
        trial, = db.execute("SELECT id FROM trials WHERE phase='manual_recovery'").fetchone()

        def check(msg="slow", *, commit=True, identity=digest(trial), current=lambda: True):
            return reconcile(legacy.field, legacy.config, msg, identity, target=handle, commit=commit, current=current)

        with pytest.raises(ValueError):
            check()
        lamps[index]["params"]["p"] = True
        for k in ("l", "ct"):
            lamps[index]["params"][k] -= 1
            with pytest.raises((ValueError, DomainError)):
                check()
            lamps[index]["params"][k] += 1
        with pytest.raises(ValueError):
            check("different")
        with pytest.raises(ValueError):
            check(identity="a"*64)
        with pytest.raises(ValueError):
            check(current=iter([True, False]).__next__)
        assert check(commit=False)["status"] == "late_observation_matches"
        assert db.execute("SELECT phase FROM trials WHERE id=?", (trial,)).fetchone() == ("manual_recovery",)
        assert check()["status"] == "late_observation_recorded"
        assert db.execute("SELECT phase,attempts,ack,error FROM trials WHERE id=?", (trial,)).fetchone() == (
            "superseded", 1, 1, "lamp_readback_mismatch")
        assert db.execute("SELECT trial,original_phase FROM late_group_observations").fetchall() == [
            (trial, "manual_recovery")]
        with pytest.raises(ValueError):
            check()
        assert receipts() == prior
        assert send(request) == first and gw.mock_commands_sent == 1
        assert send(payload("new", False))["status"] == "verified" and gw.mock_commands_sent == 2


@pytest.mark.parametrize("problem", ["no_ack", "different_child", "interrupted", "drift", "expired"])
def test_late_group_observation_rejects_uncertain_history(lamp_group, monkeypatch, problem):
    from reconcile_late_group import digest, reconcile
    gw, lamps, payload, send, legacy, directory = lamp_group
    respond = gw.respond

    def slow(frame):
        reply = respond(frame)
        if frame["method"] == "gateway_set.prop":
            lamps[0]["params"]["p"] = False
        return reply

    monkeypatch.setattr(gw, "respond", slow)
    assert send(payload("slow", True))["status"] == "requires_review"
    lamps[0]["params"]["p"] = True
    with sqlite3.connect(directory / "state/trials.sqlite") as db:
        trial, = db.execute("SELECT id FROM trials WHERE phase='manual_recovery'").fetchone()
        if problem == "no_ack":
            db.execute("UPDATE trials SET ack=0 WHERE id=?", (trial,))
        elif problem == "different_child":
            db.execute("UPDATE absolute_power_messages SET message=? WHERE trial=?", ("a"*64, trial))
        elif problem == "interrupted":
            db.execute("UPDATE trials SET phase='applying' WHERE id=?", (trial,))
        elif problem == "expired":
            legacy.config["expires_at"] = time.time() - 1
        elif problem == "drift":
            monkeypatch.setattr("reconcile_late_group.time.sleep",
                                lambda _: lamps[0]["params"].update(p=False))
        db.commit()
        state = db.execute("SELECT * FROM trials ORDER BY rowid").fetchall()
        with pytest.raises(ValueError):
            reconcile(legacy.field, legacy.config, "slow", digest(trial), commit=True, current=lambda: True)
        assert db.execute("SELECT * FROM trials ORDER BY rowid").fetchall() == state
        assert gw.mock_commands_sent == 1


@pytest.fixture
def late_turn(lamp_group, monkeypatch):
    """Use the same scope calculation as the resident registered executor."""
    import field_cli
    gw, lamps, payload, send, legacy, directory = lamp_group
    original = field_cli.run

    def registered(*args, **kwargs):
        scope = field_cli.registration_scope(json.loads(json.dumps(legacy.config, default=str)))
        return original(*args, **kwargs, late_scope=scope)

    monkeypatch.setattr(field_cli, "run", registered)
    return lamp_group


def hold_back(gw, lamps, indices, monkeypatch):
    respond = gw.respond

    def slow(frame):
        reply = respond(frame)
        if frame["method"] == "gateway_set.prop":
            for i in indices:
                lamps[i]["params"]["p"] = False
        return reply

    monkeypatch.setattr(gw, "respond", slow)


@pytest.mark.parametrize("indices", [(0,), (1, 3), (0, 1, 2, 3)])
def test_new_enrolled_group_observes_late_members_and_never_replays(late_turn, monkeypatch, indices):
    gw, lamps, payload, send, _, directory = late_turn
    request = payload("original", True)
    with monkeypatch.context() as m:
        hold_back(gw, lamps, indices, m)
        first = send(request)
    assert first["status"] == "requires_review" and gw.mock_commands_sent == 1
    for i in indices:
        lamps[i]["params"]["p"] = True
    assert send(request) == first and gw.mock_commands_sent == 1
    fresh = payload("fresh", False)
    after = send(fresh)
    assert after["status"] == "verified" and all(not lamp["params"]["p"] for lamp in lamps)
    assert send(fresh) == after and send(request) == first and gw.mock_commands_sent == 2
    with sqlite3.connect(directory / "state/trials.sqlite") as db:
        assert db.execute("SELECT count(*) FROM late_group_observations").fetchone() == (len(indices),)
        assert db.execute("SELECT count(*) FROM trials WHERE phase='superseded' AND ack=1 AND attempts=1 "
                          "AND error='lamp_readback_mismatch'").fetchone() == (len(indices),)


def test_enrolled_single_after_group_never_replays_or_relabels_original(late_turn, office, monkeypatch):
    gw, lamps, payload, send, _, directory = late_turn
    _, turn, _, _ = office
    old = payload("slow", True)
    with monkeypatch.context() as m:
        hold_back(gw, lamps, [0], m)
        first = send(old)
    lamps[0]["params"]["p"] = True
    assert first["status"] == "requires_review"
    new = ("single", "现在只关测试灯", True, "turn_off")
    assert turn(*new)["executed"] is True and gw.mock_commands_sent == 2
    assert turn(*new)["executed"] is True and send(old) == first and gw.mock_commands_sent == 2
    assert [lamp["params"]["p"] for lamp in lamps] == [False, True, True, True]


def test_unchanged_member_requires_quiet_period_and_new_approved_turn(late_turn, monkeypatch):
    gw, lamps, payload, send, _, directory = late_turn
    original = payload("slow", True)
    with monkeypatch.context() as m:
        hold_back(gw, lamps, [2], m)
        first = send(original)
    assert send(payload("too-soon", False))["status"] == "previous_power_unresolved"
    assert send(original) == first and gw.mock_commands_sent == 1
    with sqlite3.connect(directory / "state/trials.sqlite") as db:
        db.execute("UPDATE group_late_candidates SET recorded=recorded-31")
    assert send(original) == first and gw.mock_commands_sent == 1
    result = send(payload("new-off", False))
    assert result["status"] == "verified" and result["members"][2]["executed"] is False
    assert gw.mock_commands_sent == 2 and all(not lamp["params"]["p"] for lamp in lamps)
    with sqlite3.connect(directory / "state/trials.sqlite") as db:
        row, = db.execute("SELECT observed FROM late_group_observations").fetchone()
        assert json.loads(row)["p"] is False


@pytest.mark.parametrize("fault", ["grant", "brightness", "kelvin", "missing", "changed_receipt", "future", "ack"])
def test_late_group_guard_rolls_back_whole_new_group(late_turn, monkeypatch, fault):
    gw, lamps, payload, send, legacy, directory = late_turn
    with monkeypatch.context() as m:
        hold_back(gw, lamps, [0, 3], m)
        assert send(payload("first", True))["status"] == "requires_review"
    for lamp in lamps:
        lamp["params"]["p"] = True
    with sqlite3.connect(directory / "state/trials.sqlite") as db:
        if fault == "grant":
            legacy.config["grant"] += "-new"
        elif fault == "brightness":
            lamps[3]["params"]["l"] -= 1
        elif fault == "kelvin":
            lamps[3]["params"]["ct"] += 1
        elif fault == "missing":
            db.execute("DELETE FROM group_late_candidates")
        elif fault == "changed_receipt":
            db.execute("UPDATE lamp_power_groups SET receipt=receipt || ' '")
        elif fault == "future":
            db.execute("UPDATE group_late_candidates SET recorded=recorded+60")
        elif fault == "ack":
            db.execute("UPDATE trials SET ack=0 WHERE phase='manual_recovery'")
        db.commit()
        before = db.execute("SELECT * FROM trials ORDER BY rowid").fetchall()
        assert send(payload("next", False)).get("status") != "verified"
        assert gw.mock_commands_sent == 1
        assert db.execute("SELECT * FROM trials ORDER BY rowid").fetchall() == before
        assert db.execute("SELECT count(*) FROM lamp_power_groups").fetchone() == (1,)
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='late_group_observations'").fetchone():
            assert db.execute("SELECT count(*) FROM late_group_observations").fetchone() == (0,)


@pytest.mark.parametrize("office", [3], indirect=True)
@pytest.mark.parametrize("case", ["match", "reread", "revoked", "stale", "changed", "failed"])
def test_prepared_final_identity_still_requires_live_reads_and_current_grant(office, monkeypatch, case):
    gateway, turn, legacy, _ = office
    gateway.nodes[0]["params"]["p"] = False
    first, second = gateway.reader(), gateway.reader()
    from concurrent.futures import Future

    prepared = Future()
    if case == "failed":
        prepared.set_exception(ValueError("Identity changed"))
    else:
        prepared.set_result(second)
    turn.final_seed = (first, prepared)
    monkeypatch.setattr(legacy.field, "_reader", lambda _: gateway.reader() if case == "reread" else first)
    original = turn.monitor.consume_power_reader
    seen = []

    def consume(reader):
        seen.append(reader is second)
        if case == "revoked":
            legacy.config["expires_at"] = 0
        if case == "stale":
            raise ValueError("Changed gateway")
        if case == "changed":
            gateway.nodes[0]["params"]["p"] = True
        return original(reader)

    monkeypatch.setattr(turn.monitor, "consume_power_reader", consume)
    command = ("one", "打开测试灯", False, "turn_on")
    result = turn(*command)
    assert seen == ([] if case == "failed" else [case != "reread"])
    assert turn.monitor.started == int(case == "reread")
    expected = case in ("match", "reread")
    assert (result["executed"] is True) == expected
    assert gateway.mock_commands_sent == int(expected)
    if expected:
        assert turn(*command) == result
        assert gateway.mock_commands_sent == len(seen) == 1


@pytest.mark.parametrize("fault", [
    None, "power", "brightness", "kelvin", "rename", "duplicate", "offline", "moved",
    "expired", "tamper", "other_turn", "wrong_handle", "revoke", "rotate", "lost_reply",
])
def test_signed_baseline_and_one_fresh_check(office, monkeypatch, fault):
    """Exercise a smaller read budget without publishing a new field or web protocol."""
    from datetime import UTC, datetime, timedelta

    import absolute_lamp
    from compare_lamp_baseline import bind_observation, final_read, read_baseline
    from lamp_score_receipt import NAMED_LAMP, lamp_context, request_digest, sign
    from site_lamp_status import observe_devices

    gw, _, legacy, directory = office
    field, cfg = legacy.field, legacy.config
    target, key = cfg["target"], cfg["web_score_key_file"]
    name = gw.nodes[0]["n"]
    room = observe_devices({**target, "read_nodes": [{**target, "label": "lamp"}]},
                           reader=gw.reader(), for_model=True)
    if fault == "expired":
        room["observed_at"] = (datetime.now(UTC) - timedelta(seconds=5)).isoformat()
    if fault == "wrong_handle":
        room["lamp_bindings"][name]["target_handle"] = "a" * 64
    ctx = lamp_context("employee", "room", "one", "打开测试灯")
    advice = sign(key, dict(mode="advice", model="home-decision-9b", executed=False, lamp_name=name,
                            power_before=False, model_action="turn_on", inference_ms=11), ctx, NAMED_LAMP)
    if fault in ("expired", "wrong_handle"):
        with pytest.raises(ValueError):
            bind_observation(key, room, advice)
        assert gw.mock_commands_sent == 0
        return
    signed = bind_observation(key, room, advice)
    if fault == "tamper":
        signed[0]["brightness"] += 1
    if fault == "other_turn":
        ctx = lamp_context("employee", "room", "two", "打开测试灯")

    node = gw.nodes[0]
    if fault == "power":
        node["params"]["p"] = True
    if fault == "brightness":
        node["params"]["l"] += 1
    if fault == "kelvin":
        node["params"]["ct"] += 1
    if fault == "rename":
        node["n"] = "其他灯"
    if fault == "duplicate":
        gw.nodes[1]["n"] = name
    if fault == "offline":
        node["o"] = False
    if fault == "moved":
        node["roomid"] += 1

    calls = []
    reply = gw.respond

    def record(request):
        calls.append((request["method"], request.get("params", {}).get("id")))
        if request["method"] == "gateway_get.node":
            if fault == "revoke":
                cfg["expires_at"] = 0
            if fault == "rotate":
                key.write_bytes(b"rotated" * 10)
            if fault == "lost_reply":
                return {"id": request["id"], "error": "synthetic"}
        return reply(request)

    monkeypatch.setattr(gw, "respond", record)
    native = field._state
    pending = False

    def initial(reader, policy):
        nonlocal pending
        assert reader.host == "127.0.0.1" and policy.node_id == target["node_id"]
        pending = True
        return read_baseline(field, key, ctx, advice, signed)

    def active():
        return cfg["expires_at"] > time.time()

    def checked(reader, policy):
        nonlocal pending
        if not pending:
            return native(reader, policy)
        pending = False
        return final_read(reader, policy, native, target=target, advice=advice,
                          key_file=key, context=ctx, active=active, signed=signed)

    monkeypatch.setattr(field, "_state", checked)
    message = request_digest("employee", "room", "one", "")
    scope = hashlib.sha256(json.dumps(ctx, separators=(",", ":")).encode()).hexdigest()

    def submit():
        return absolute_lamp.set_power(field, cfg["owner_token_file"].read_text(), None,
                                      message, scope, False, True, late_scope="test",
                                      enrolled=active, initial_read=initial,
                                      check_name=lambda reader, policy: final_read(
                                          reader, policy, native, target=target, advice=advice,
                                          key_file=key, context=ctx, active=active))

    if fault:
        with pytest.raises((ValueError, DomainError)):
            submit()
        assert gw.mock_commands_sent == 0
        with sqlite3.connect(directory / "state/trials.sqlite") as db:
            records = db.execute("SELECT phase, attempts FROM trials").fetchall()
        if fault in ("tamper", "other_turn"):
            assert not calls and not records
        else:
            assert records == [("superseded", 0)]
        if fault == "lost_reply":
            fault = None
            assert submit()["status"] == "superseded"
            assert gw.mock_commands_sent == 0
            ctx = lamp_context("employee", "room", "next", "打开测试灯")
            message = request_digest("employee", "room", "next", "")
            scope = hashlib.sha256(json.dumps(ctx, separators=(",", ":")).encode()).hexdigest()
            room = observe_devices({**target, "read_nodes": [{**target, "label": "lamp"}]},
                                   reader=gw.reader(), for_model=True)
            new = {k: v for k, v in advice.items() if k not in ("receipt_context", "signature", "issued_at")}
            advice = sign(key, new, ctx, NAMED_LAMP)
            signed = bind_observation(key, room, advice)
            assert submit()["status"] == "applied" and gw.mock_commands_sent == 1
        return
    receipt = submit()
    assert receipt["status"] == "applied" and receipt["last_write_acknowledged"] is True
    topology, whole = ("gateway_get.topology", None), ("gateway_get.node", 0)
    assert calls == [topology, whole, ("gateway_set.prop", None), topology, ("gateway_get.node", 101)]
    calls.clear()
    assert submit() == receipt and calls == [topology, whole]
    assert gw.mock_commands_sent == 1


@pytest.mark.parametrize("phase, attempts, ack", [("applying", 1, None), ("applied", 1, 1), ("prepared", 1, None)])
def test_rejected_observation_never_retires_a_possible_write(office, monkeypatch, phase, attempts, ack):
    import absolute_lamp

    _, _, legacy, directory = office
    field = legacy.field

    def fail(db, policy, row, action, trial, authorize):
        with db:
            db.execute("UPDATE trials SET phase=?, attempts=?, ack=? WHERE id=?", (phase, attempts, ack, trial))
        raise absolute_lamp.FinalObservationRejected("synthetic uncertainty")

    monkeypatch.setattr(field, "_act", fail)
    with pytest.raises(absolute_lamp.FinalObservationRejected):
        absolute_lamp.set_power(field, legacy.config["owner_token_file"].read_text(), None,
                                "a" * 64, "b" * 64, False, True)
    with sqlite3.connect(directory / "state/trials.sqlite") as db:
        assert db.execute("SELECT phase, attempts, ack FROM trials").fetchall() == [(phase, attempts, ack)]


@pytest.fixture
def baseline_bridge(office, tmp_path, monkeypatch):
    """Real HTTP handler, private pipes and pinned native module. Only discovery and the LAN are fake."""
    import threading
    from http.server import HTTPServer
    from types import SimpleNamespace

    import field_cli
    from site_field_process import NAMED_LAMP_RELEASE, NativeFieldProcess
    from site_lamp_turn import Handler, PowerIdentity

    gateway, _, legacy, _ = office
    registration = tmp_path / "test-site.json"
    cli = tmp_path / "field_cli.py"
    root = Path(__file__).resolve().parents[1]
    archive = os.environ["LDM_NAMED_FIELD_ARCHIVE"]
    cli.write_text("""
import importlib.util, sys
from pathlib import Path
root, project = Path(__file__).parent, Path(PROJECT)
sys.path[:0] = [str(project / folder) for folder in
                ("packaging/office-windows", "scripts", "plugins/office-lamp", "src")]
import field_cli, site_lamp_status
from ldm.yeelight import YeelightReader
spec = importlib.util.spec_from_file_location("ldm.reviewed_field", root / "lamp_control.py")
field = importlib.util.module_from_spec(spec)
spec.loader.exec_module(field)
field._policy_directory = lambda: root / "policy"

class Monitor(site_lamp_status.RegisteredGatewayMonitor):
    def __init__(self, config, **kwargs):
        import time
        from types import SimpleNamespace
        super().__init__(config, **kwargs)
        gateway = SimpleNamespace(host="127.0.0.1", identity=config["gateway_identity"])
        self.latest = (time.monotonic(), gateway, ())
        self.first_scan.set()
    def monitored_interfaces(self): return ()
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def reader(self):
        if (root / "reject-group-identity").exists():
            raise ValueError("gateway mismatch")
        if (root / "slow-group-identity").exists():
            import time
            time.sleep(float((root / "slow-group-identity").read_text()))
        return YeelightReader("127.0.0.1", PORT)
    def prepare_power_reader(self): return (None, None, self.reader())
    def consume_power_reader(self, prepared):
        if (root / "fail-second-check").exists():
            self.consumed = getattr(self, "consumed", 0) + 1
            if self.consumed == 2:
                raise ValueError("expired second identity probe")
        return prepared[2]

site_lamp_status.YeelightReader = lambda host: YeelightReader(host, PORT)
site_lamp_status.RegisteredGatewayMonitor = Monitor
sys.exit(field_cli.serve(field, Path(sys.argv[1]), sys.argv[2], Path(sys.argv[-1])))
""".replace("PROJECT", repr(str(root))).replace("PORT", str(gateway.address[1])), encoding="utf-8")
    cmd = [sys.executable, "-B", str(cli), archive, NAMED_LAMP_RELEASE]
    config = {**legacy.config, "lamp_cli": cmd, "environment": "office"}
    registration.write_text(json.dumps(config, default=str))
    cfg = json.loads(registration.read_bytes())
    scope = field_cli.registration_scope(cfg)
    for name, version in (("transport", "ordered"), ("identity", "udp-joint"), ("baseline", "baseline")):
        (tmp_path / f"lamp-{name}.txt").write_bytes(f"{version}-v1 {scope}".encode())
    events = []
    answer = gateway.respond

    def capture(req):
        events.append((req["method"], req.get("params", {}).get("id")))
        return answer(req)

    monkeypatch.setattr(gateway, "respond", capture)
    with NativeFieldProcess(cmd, registration) as worker, HTTPServer(("127.0.0.1", 0), Handler) as server:
        monitor = SimpleNamespace(config=cfg["target"], prepare_power_reader=gateway.reader,
                                  consume_power_reader=lambda reader: reader)

        server.config_path, server.enrollment, server.environment = registration, cfg, "office"
        server.field_worker, server.stop_directory = worker, None
        server.auth = b"Bearer test-service"
        server.call_device = server.read_named_lamps = lambda *args: pytest.fail("Unregistered fallback")
        server.power_identity = PowerIdentity(worker, monitor, registration, cfg)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        try:
            assert worker.probe_while_reading(lambda _: None, None)[1]  # Warm only the private pipe.
            yield server, cfg, gateway, events
        finally:
            server.shutdown()
            thread.join(timeout=2)


@pytest.mark.parametrize("observe", [True, False])
def test_http_group_progress_precedes_verified_body(lamp_group, baseline_bridge, monkeypatch, observe):
    import http.client
    import threading
    from functools import partial

    from site_lamp_status import named_lamps
    from site_lamp_turn import device

    server, _, gw, events = baseline_bridge
    _, lamps, payload, _, _, _ = lamp_group
    server.call_device = partial(device, run_command=server.field_worker.run_command)
    if not observe:
        server.read_named_lamps = lambda c: named_lamps(c, reader=gw.reader())
    release = threading.Event()
    respond = gw.respond

    def wait_for_progress(frame):
        if observe and gw.mock_commands_sent and frame["method"] != "gateway_set.prop":
            assert release.wait(5), "Readback started without an observable HTTP header"
        return respond(frame)

    monkeypatch.setattr(gw, "respond", wait_for_progress)
    headers = {"Authorization": "Bearer test-service", "Content-Type": "application/json"}
    if observe:
        headers["X-Office-Observe-Power"] = "1"
    with contextlib.closing(http.client.HTTPConnection(*server.server_address, timeout=8)) as conn:
        conn.request("POST", "/absolute-lamp-group", json.dumps(payload("test", True)).encode(), headers)
        try:
            response = conn.getresponse()
            assert response.status == 200
            assert response.getheader("X-Office-Power-Ack") == ("1" if observe else None)
        finally:
            release.set()
        result = json.loads(response.read())
        assert result["status"] == "verified" and result["packet_acknowledged"] is True
        assert len(result["members"]) == len(lamps) == 4
        assert all(m["executed"] for m in result["members"])
        assert gw.mock_commands_sent == 1
    before = [method for method, _ in events]
    before = before[:before.index("gateway_set.prop")]
    assert before.count("gateway_get.node") == before.count("gateway_get.topology") == (2 if observe else 3)


@pytest.mark.parametrize("scenario", ["partial", "unchanged", "mixed", "drift", "old_client"])
def test_group_progress_requires_fresh_partial_read_and_one_final_receipt(
        lamp_group, baseline_bridge, monkeypatch, scenario):
    import http.client
    import threading

    server, _, gateway, events = baseline_bridge
    _, lamps, payload, _, _, _ = lamp_group
    release = threading.Event()
    respond = gateway.respond
    reads = []

    def delayed(frame):
        answer = respond(frame)
        if not gateway.mock_commands_sent or frame["method"] != "gateway_get.node":
            return answer
        reads.append(frame["id"])
        if len(reads) <= 2:
            nodes = [n for n in answer["nodes"] if n["pt"] == 3]
            for node in nodes[0 if scenario == "unchanged" else 1:]:
                node["params"]["p"] = False
            if scenario == "drift":
                nodes[-1]["params"]["l"] = 45
        elif scenario == "partial":
            assert release.wait(5), "No partial observation before final gateway response"
        return answer

    monkeypatch.setattr(gateway, "respond", delayed)
    headers = {"Authorization": "Bearer test-service", "Content-Type": "application/json",
               "X-Office-Observe-Power": "1"}
    if scenario != "old_client":
        headers["X-Office-Observe-Group"] = "1"
    if scenario == "mixed":
        lamps[0]["params"]["p"] = True
    body = payload("first", True)
    with contextlib.closing(http.client.HTTPConnection(*server.server_address, timeout=9)) as conn:
        conn.request("POST", "/absolute-lamp-group", json.dumps(body).encode(), headers)
        response = conn.getresponse()
        assert response.status == 200 and response.getheader("X-Office-Power-Ack") == "1"
        kind = "application/json" if scenario == "old_client" else "application/x-ndjson"
        assert response.getheader("Content-Type") == kind
        if scenario == "partial":
            try:
                assert response.readline(256) == b'{"stage":"group_partial"}\n'
            finally:
                release.set()
        final = json.loads(response.read())
        assert final["status"] == "verified" and all(
            m["status"] in {"power_observed", "already_at_state"} for m in final["members"])
    assert len(reads) == 3 and gateway.mock_commands_sent == 1
    assert sum(k == "gateway_set.prop" for k, _ in events) == 1


def test_partial_progress_does_not_promote_a_failed_group_or_replay(lamp_group, baseline_bridge, monkeypatch):
    import http.client

    server, _, gateway, events = baseline_bridge
    _, lamps, payload, _, _, directory = lamp_group
    original = gateway.respond

    def fail_last_member(frame):
        answer = original(frame)
        if frame["method"] == "gateway_set.prop":
            lamps[-1]["params"]["p"] = False
        return answer

    monkeypatch.setattr(gateway, "respond", fail_last_member)
    body = json.dumps(payload("partial-failure", True)).encode()
    headers = {"Authorization": "Bearer test-service", "Content-Type": "application/json",
               "X-Office-Observe-Power": "1", "X-Office-Observe-Group": "1"}
    for replay in (False, True):
        with contextlib.closing(http.client.HTTPConnection(*server.server_address, timeout=10)) as conn:
            conn.request("POST", "/absolute-lamp-group", body, headers)
            response = conn.getresponse()
            assert response.status == 200
            if not replay:
                assert response.getheader("X-Office-Power-Ack") == "1"
                assert response.readline(256) == b'{"stage":"group_partial"}\n'
            else:
                assert response.getheader("X-Office-Power-Ack") is None
            result = json.loads(response.read())
            assert result["status"] == "requires_review" and result["packet_acknowledged"] is True
            assert [row["executed"] for row in result["members"]] == [True, True, True, None]
            assert result["members"][-1]["status"] == "pending_reconciliation"
    with sqlite3.connect(directory / "state/trials.sqlite") as db:
        receipt, = db.execute("SELECT receipt FROM lamp_power_groups").fetchone()
        timing = json.loads(receipt)["timing"]
        assert timing["first_changed_member_ms"] == timing["partial_observed_ms"]
        assert "all_members_ms" not in timing
    assert gateway.mock_commands_sent == 1 and sum(k == "gateway_set.prop" for k, _ in events) == 1


def _post_resident_group(server, body):
    import http.client
    with contextlib.closing(http.client.HTTPConnection(*server.server_address, timeout=8)) as conn:
        conn.request("POST", "/absolute-lamp-group", json.dumps(body).encode(), {
            "Authorization": "Bearer test-service", "Content-Type": "application/json", "X-Office-Observe-Power": "1"})
        response = conn.getresponse()
        raw = response.read()
        return response.status, response.getheader("X-Office-Power-Ack"), json.loads(raw) if response.status == 200 else {}


def _group_observation(lamps, req):
    from datetime import UTC, datetime

    advice = req["advice"]
    members = advice["members"]
    when = datetime.now(UTC).isoformat()
    devices = []
    bindings = {}
    for i, (m, lamp) in enumerate(zip(members, lamps, strict=True)):
        params = lamp["params"]
        devices.append(dict(label=f"light-{i}", product_type=3, display_name=m["name"], online=True,
                            demo_lamp=m["handle"] is None,
                            state=dict(power=m["before"], brightness_percent=params["l"],
                                       color_temperature_kelvin=params["ct"])))
        bindings[m["name"]] = dict(bound=True, target_handle=m["handle"])
    snapshot = dict(devices=devices, lamp_bindings=bindings, observed_at=when, group_lamp_power=True)
    score = dict(action=advice["model_action"], target="group", observed_at=when,
                 members=[row["label"] for row in devices])
    return snapshot, score


def _signed_group_request(lamp_group, message, goal):
    from lamp_score_receipt import bind_group_observation

    _, lamps, payload, _, legacy, _ = lamp_group
    req = payload(message, goal)
    room, score = _group_observation(lamps, req)
    req["group_baseline"] = bind_group_observation(legacy.config["web_score_key_file"], room, req["advice"], score)
    return req


@pytest.mark.parametrize("renamed", [False, True])
def test_group_arriving_during_hint_still_checks_live_names(lamp_group, baseline_bridge, monkeypatch, renamed):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from types import SimpleNamespace

    server, _, gateway, events = baseline_bridge
    worker = server.field_worker
    lock = worker.lock
    entered, requested = Event(), Event()
    _, lamps, *_ = lamp_group
    body = _signed_group_request(lamp_group, "during-hint", True)

    def acquire(*args, **kwargs):
        acquired = lock.acquire(*args, **kwargs)
        if not acquired:
            requested.set()
        return acquired

    def hold_hint(_):
        entered.set()
        assert requested.wait(3)
        if renamed:
            lamps[-1]["n"] = "changed"

    with monkeypatch.context() as patch, ThreadPoolExecutor(1) as pool:
        patch.setattr(worker, "lock", SimpleNamespace(acquire=acquire, release=lock.release))
        hint = pool.submit(worker.probe_while_reading, hold_hint, None, require_marker=True)
        assert entered.wait(2)
        status, ack, result = _post_resident_group(server, body)
        assert hint.result(timeout=2)[1]
    assert requested.is_set()
    assert gateway.mock_commands_sent == sum(k == "gateway_set.prop" for k, _ in events) == int(not renamed)
    if renamed:
        assert status == 403 and ack is None
    else:
        assert status == 200 and ack and result["status"] == "verified"
        assert result["packet_acknowledged"] and all(m["executed"] for m in result["members"])


@pytest.mark.parametrize("bad", ["order", "timestamp", "name", "duplicate", "handle", "bound", "online",
                                  "power", "brightness", "kelvin", "wrong_goal", "not_group", "missing_row"])
def test_signed_group_is_built_from_the_exact_scorer_input(lamp_group, bad):
    from lamp_score_receipt import bind_group_observation

    _, lamps, payload, _, legacy, _ = lamp_group
    request = payload("binding", True)
    room, score = _group_observation(lamps, request)
    last = room["devices"][-1]
    binding = room["lamp_bindings"][last["display_name"]]
    if bad == "order":
        score["members"].reverse()
    elif bad == "timestamp":
        score["observed_at"] = "other"
    elif bad == "name":
        last["display_name"] = "unbound"
    elif bad == "duplicate":
        room["devices"].append(dict(last))
    elif bad == "handle":
        binding["target_handle"] = "0" * 64
    elif bad == "bound":
        binding["bound"] = False
    elif bad == "online":
        last["online"] = False
    elif bad == "power":
        last["state"]["power"] = not last["state"]["power"]
    elif bad == "brightness":
        last["state"]["brightness_percent"] = True
    elif bad == "kelvin":
        last["state"]["color_temperature_kelvin"] = 8000
    elif bad == "wrong_goal":
        score["action"] = "turn_off"
    elif bad == "not_group":
        score["target"] = "single"
    else:
        score["members"].pop()
    with pytest.raises(ValueError):
        bind_group_observation(legacy.config["web_score_key_file"], room, request["advice"], score)


def test_signed_group_has_one_live_final_and_independent_readback(lamp_group, baseline_bridge):
    server, _, gateway, events = baseline_bridge
    _, lamps, _, _, _, directory = lamp_group
    for lamp in lamps:
        lamp["params"]["p"] = False
    pair = [("gateway_get.topology", None), ("gateway_get.node", 0)]
    for n, goal in enumerate((True, False), 1):
        body = _signed_group_request(lamp_group, f"repeat-{n}", goal)
        events.clear()
        status, ack, result = _post_resident_group(server, body)
        assert (status, ack, result["status"]) == (200, "1", "verified")
        assert all(x["params"]["p"] is goal for x in lamps)
        assert events == [*pair, ("gateway_set.prop", None), *pair]
        assert gateway.mock_commands_sent == n
        events.clear()
        assert _post_resident_group(server, body) == (200, None, result)
        assert sorted(events) == sorted(pair) and gateway.mock_commands_sent == n

    with sqlite3.connect(directory / "state/trials.sqlite") as db:
        receipts = [json.loads(x[0]) for x in db.execute("SELECT receipt FROM lamp_power_groups")]
    assert len(receipts) == 2
    for r in receipts:
        timing = r["timing"]
        assert "signed_initial_ms" in timing and "ordered_initial_ms" not in timing
        assert "ordered_final_ms" in timing and timing["observation_attempts"] == 1


@pytest.mark.parametrize("mode", ["enabled", "other_registration", "identity", "revoked", "changed", "missing_ack",
                                  "slow", "slow_drift", "expired"])
def test_parallel_group_uses_the_signed_actor_and_live_room(lamp_group, baseline_bridge, tmp_path, monkeypatch, mode):
    import field_cli

    server, cfg, gateway, events = baseline_bridge
    _, lamps, _, _, _, directory = lamp_group
    for lamp in lamps:
        lamp["params"]["p"] = False
    marker = tmp_path / "lamp-group-overlap.txt"
    scope = field_cli.registration_scope(cfg)
    marker.write_text("group-overlap-v1 " + (scope if mode != "other_registration" else "wrong"))
    if mode == "identity":
        (tmp_path / "reject-group-identity").touch()
    if mode in ("slow", "slow_drift", "expired"):
        (tmp_path / "slow-group-identity").write_text("2.1" if mode == "expired" else "0.45")
    respond = gateway.respond

    def change(frame):
        if frame["method"] == "gateway_get.node":
            if mode == "revoked":
                marker.unlink(missing_ok=True)
            if mode == "changed" or (mode == "slow_drift" and len(events) == 3):
                lamps[0]["params"]["ct"] -= 100
        result = respond(frame)
        if frame["method"] == "gateway_set.prop" and mode == "missing_ack":
            result["result"] = "not-confirmed"
        return result

    monkeypatch.setattr(gateway, "respond", change)
    body = _signed_group_request(lamp_group, "signed-overlap", True)
    _, ack, result = _post_resident_group(server, body)
    sent = mode in ("enabled", "other_registration", "missing_ack", "slow")
    assert gateway.mock_commands_sent == int(sent)
    assert events[:2] == [("gateway_get.topology", None), ("gateway_get.node", 0)]
    if mode in ("slow", "slow_drift"):
        assert events[2:4] == events[:2]
    if mode == "expired":
        assert len(events) == 2
    with sqlite3.connect(directory / "state/trials.sqlite") as db:
        if not sent:
            assert ack is None and result.get("status") != "verified"
            for table in ("trials", "lamp_power_groups", "absolute_power_messages"):
                assert db.execute(f"SELECT count(*) FROM {table}").fetchone() == (0,)
            return
        timing = json.loads(db.execute("SELECT receipt FROM lamp_power_groups").fetchone()[0])["timing"]
        assert ("joint_final_ms" in timing) == (mode != "other_registration")
        if mode == "slow":
            assert timing["joint_refresh"] == 1 and timing["joint_observation_age_ms"] > 250
    if mode == "missing_ack":
        assert ack is None and result.get("status") != "verified"
    else:
        assert ack == "1" and result["status"] == "verified"
        assert all(m["executed"] for m in result["members"])
    assert _post_resident_group(server, body)[1] is None
    assert gateway.mock_commands_sent == 1


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("fault", ["brightness", "kelvin", "power", "rename", "duplicate", "offline",
                                    "rejected", "wrong_id", "changed_grant", "lost_baseline"])
def test_signed_group_rechecks_every_member_before_commit(lamp_group, baseline_bridge, monkeypatch, tmp_path,
                                                         fault, overlap):
    import field_cli

    server, cfg, gateway, events = baseline_bridge
    if overlap:
        (tmp_path / "lamp-group-overlap.txt").write_text("group-overlap-v1 " + field_cli.registration_scope(cfg))
    _, lamps, _, _, _, directory = lamp_group
    body = _signed_group_request(lamp_group, "drift", True)
    respond = gateway.respond

    def change(frame):
        if frame["method"] == "gateway_get.node":
            if fault == "brightness":
                lamps[-1]["params"]["l"] -= 1
            elif fault == "kelvin":
                lamps[-1]["params"]["ct"] -= 1
            elif fault == "power":
                lamps[-1]["params"]["p"] = not lamps[-1]["params"]["p"]
            elif fault == "rename":
                lamps[-1]["n"] = "Changed"
            elif fault == "duplicate":
                lamps[-1]["n"] = lamps[0]["n"]
            elif fault == "offline":
                lamps[-1]["o"] = False
            elif fault == "changed_grant":
                (tmp_path / "test-site.json").write_text("{}")
            elif fault == "lost_baseline":
                (tmp_path / "lamp-baseline.txt").write_text("different")
            answer = respond(frame)
            if fault == "rejected":
                answer["error"] = "denied"
            if fault == "wrong_id":
                answer["id"] += 1
            return answer
        return respond(frame)

    monkeypatch.setattr(gateway, "respond", change)
    _, ack, result = _post_resident_group(server, body)
    assert ack is None and result.get("status") != "verified"
    assert len(events) == 2 and gateway.mock_commands_sent == 0
    with sqlite3.connect(directory / "state/trials.sqlite") as db:
        for table in ("trials", "lamp_power_groups", "absolute_power_messages"):
            assert db.execute(f"SELECT count(*) FROM {table}").fetchone() == (0,)


@pytest.mark.parametrize("fault", ["tampered", "other_request", "stale", "future", "missing", "bad_tag",
                                    "unknown_field", "bad_mode", "wrong_scope", "disabled", "no_worker"])
def test_invalid_group_observation_never_falls_back(lamp_group, baseline_bridge, tmp_path, fault):
    from datetime import UTC, datetime, timedelta

    from lamp_score_receipt import _GROUP_BASELINE_DOMAIN, signature

    server, cfg, gateway, events = baseline_bridge
    _, _, payload, send, _, _ = lamp_group
    req = _signed_group_request(lamp_group, "one", True)
    body, tag = req["group_baseline"]
    if fault == "tampered":
        body["states"][0]["brightness"] = 49
    elif fault == "other_request":
        req["advice"] = payload("other", True)["advice"]
        req["message"] = "other"
    elif fault in ("stale", "future"):
        body["observed_at"] = (datetime.now(UTC) + timedelta(seconds=-3 if fault == "stale" else 1)).isoformat()
        req["group_baseline"] = [body, signature(cfg["web_score_key_file"], body, _GROUP_BASELINE_DOMAIN)]
    elif fault == "missing":
        body["states"].pop()
    elif fault == "bad_tag":
        req["group_baseline"] = [body, "x" * 64]
    elif fault == "unknown_field":
        body["states"][0]["power"] = False
    elif fault == "bad_mode":
        req["group_baseline"] = None
    elif fault == "wrong_scope":
        (tmp_path / "lamp-baseline.txt").write_text("wrong registration")
    elif fault == "disabled":
        (tmp_path / "lamp-transport.txt").write_text("wrong registration")
    else:
        with pytest.raises(PermissionError):
            send(req)
        assert not events and gateway.mock_commands_sent == 0
        return
    status, ack, _ = _post_resident_group(server, req)
    assert status == 403 and ack is None
    assert not events and gateway.mock_commands_sent == 0


def test_resident_group_reuses_only_after_ack_and_resets_cadence(lamp_group, baseline_bridge, monkeypatch):
    server, _, gateway, events = baseline_bridge
    _, lamps, payload, _, _, directory = lamp_group
    for lamp in lamps:
        lamp["params"]["p"] = False
    respond = gateway.respond
    post = []
    writing = False

    def delayed_read(frame):
        nonlocal writing
        answer = respond(frame)
        if frame["method"] == "gateway_set.prop":
            writing = True
            post.append([])
        elif writing and frame["method"] == "gateway_get.node":
            assert frame["params"] == {"id": 0}
            post[-1].append(frame["id"])
            if len(post) <= 2 and len(post[-1]) <= 3:
                for node in answer["nodes"]:
                    if node["pt"] == 3:
                        node["params"]["p"] = not node["params"]["p"]
        return answer

    monkeypatch.setattr(gateway, "respond", delayed_read)
    for i in range(4):
        previous = len(events)
        status, ack, result = _post_resident_group(server, payload(f"cycle-{i}", not i % 2))
        writing = False
        assert (status, ack, result["status"]) == (200, "1", "verified")
        assert all(row["executed"] for row in result["members"])
        methods = [m for m, _ in events[previous:]]
        assert methods.count("gateway_set.prop") == 1
        assert methods[:methods.index("gateway_set.prop")].count("gateway_get.topology") == 2
        assert methods[methods.index("gateway_set.prop") + 1:] == [
            "gateway_get.topology", "gateway_get.node"] * len(post[-1])
        assert post[-1] == list(range(post[-1][0], post[-1][0] + 2 * len(post[-1]), 2))
    assert list(map(len, post)) == [4, 4, 1, 1]
    with sqlite3.connect(directory / "state/trials.sqlite") as db:
        spans = [json.loads(r[0])["timing"] for r in
                 db.execute("SELECT receipt FROM lamp_power_groups ORDER BY rowid")]
    assert [s["observation_attempts"] for s in spans] == [4, 4, 1, 1]
    assert [s["first_scheduled_poll_ms"] for s in spans] == [0, 0, 250, 0]
    assert spans[2]["first_changed_member_ms"] >= 250
    assert spans[3]["first_changed_member_ms"] < 250
    assert gateway.mock_commands_sent == 4


@pytest.mark.parametrize("ordered", [False, True])
def test_group_preflight_is_scoped_to_the_registered_transport(lamp_group, baseline_bridge, monkeypatch,
                                                             tmp_path, ordered):
    server, _, gw, events = baseline_bridge
    _, lamps, payload, _, _, directory = lamp_group
    for lamp in lamps:
        lamp["params"]["p"] = False
    if not ordered:
        (tmp_path / "lamp-transport.txt").write_bytes(b"ordered-v1 wrong-registration")
    ids = []
    respond = gw.respond

    def record(frame):
        if frame["method"] != "gateway_set.prop" and not gw.mock_commands_sent:
            ids.append(frame["id"])
        return respond(frame)

    monkeypatch.setattr(gw, "respond", record)
    status, ack, result = _post_resident_group(server, payload("registered", True))
    assert (status, ack, result["status"]) == (200, "1", "verified")
    assert len(ids) == 4 and gw.mock_commands_sent == 1
    if ordered:
        assert len(set(ids)) == 4 and ids[0] + 2 < ids[2]
    with sqlite3.connect(directory / "state/trials.sqlite") as db:
        receipt, = db.execute("SELECT receipt FROM lamp_power_groups").fetchone()
    timing = json.loads(receipt)["timing"]
    assert ("ordered_initial_ms" in timing) is ordered
    assert ("ordered_final_ms" in timing) is ordered


@pytest.mark.parametrize("fault", ["stale", "refusal", "invalid", "brightness", "kelvin", "offline"])
def test_interrupted_or_changed_final_group_sample_aborts_reservations(lamp_group, baseline_bridge,
                                                                      monkeypatch, fault):
    server, _, gw, events = baseline_bridge
    _, lamps, payload, _, _, directory = lamp_group
    respond = gw.respond
    ids = []

    def change_final(frame):
        answer = respond(frame)
        ids.append(frame["id"])
        if len(ids) == 4:
            assert frame["method"] == "gateway_get.node"
            if fault == "stale":
                answer["id"] = ids[1]
            elif fault == "refusal":
                answer["error"] = "refused"
            elif fault == "invalid":
                answer["nodes"] = None
            else:
                node, = [n for n in answer["nodes"] if n["id"] == lamps[-1]["id"]]
                if fault == "offline":
                    node["o"] = False
                else:
                    node["params"]["l" if fault == "brightness" else "ct"] -= 1
        return answer

    monkeypatch.setattr(gw, "respond", change_final)
    _, ack, result = _post_resident_group(server, payload("last-read", True))
    assert ack is None and result.get("status") != "verified"
    assert len(ids) == len(set(ids)) == 4 and gw.mock_commands_sent == 0
    with sqlite3.connect(directory / "state/trials.sqlite") as db:
        for table in ("trials", "lamp_power_groups", "absolute_power_messages"):
            assert db.execute(f"SELECT count(*) FROM {table}").fetchone() == (0,)


@pytest.mark.parametrize("fault", ["rename", "duplicate", "offline", "late_rename", "late_power", "signature",
                                    "mismatched_args", "busy"])
def test_group_joint_observation_never_weakens_live_checks(lamp_group, baseline_bridge, monkeypatch, fault):
    server, _, gateway, events = baseline_bridge
    _, lamps, payload, _, _, directory = lamp_group
    body = payload("verify", True)
    if fault == "rename":
        lamps[-1]["n"] = "另一盏"
    elif fault == "duplicate":
        lamps[-1]["n"] = lamps[0]["n"]
    elif fault == "offline":
        lamps[-1]["o"] = False
    elif fault in ("late_power", "late_rename"):
        answer = gateway.respond
        def changed(frame):
            if len(events) == 2:
                if fault == "late_power":
                    lamps[-1]["params"]["p"] = True
                else:
                    lamps[-1]["n"] = "换了名字"
            return answer(frame)
        monkeypatch.setattr(gateway, "respond", changed)
    else:
        run = server.field_worker.run_command
        def changed(command, **kwargs):
            if fault == "busy":
                with server.field_worker.lock:
                    return run(command, **kwargs)
            if fault == "signature":
                kwargs["checked_group"]["advice"]["members"][1]["name"] = "篡改"
            else:
                command[-1] = str(int(command[-1]) + 1)
            return run(command, **kwargs)
        monkeypatch.setattr(server.field_worker, "run_command", changed)
    status, ack, result = _post_resident_group(server, body)
    assert ack is None and gateway.mock_commands_sent == 0
    if fault in ("late_power", "busy"):
        assert status == 200 and result["status"] == "pending_reconciliation"
    else:
        assert status == 403
    if fault.startswith("late_"):
        assert len(events) == 4
    if fault in ("signature", "mismatched_args", "busy"):
        assert not events
    db_file = directory / "state/trials.sqlite"
    if db_file.is_file():
        with sqlite3.connect(db_file) as db:
            assert db.execute("SELECT count(*) FROM lamp_power_groups").fetchone()[0] == 0
            assert db.execute("SELECT count(*) FROM trials").fetchone()[0] == 0


def test_joint_group_replay_still_requires_live_names(lamp_group, baseline_bridge):
    server, _, gw, events = baseline_bridge
    _, lamps, payload, _, _, _ = lamp_group
    body = payload("replay", [True, False, True, False])
    status, ack, result = _post_resident_group(server, body)
    assert (status, ack, result["status"]) == (200, "1", "verified")
    events.clear()
    assert _post_resident_group(server, body) == (200, None, result)
    assert sorted(method for method, _ in events) == ["gateway_get.node", "gateway_get.topology"]
    lamps[0]["n"] = "另一盏"
    assert _post_resident_group(server, body) == (403, None, {})
    assert gw.mock_commands_sent == 1


def baseline_request(cfg, gw, msg, goal):
    from datetime import UTC, datetime

    from lamp_score_receipt import NAMED_LAMP, bind_observation, lamp_context, sign

    node = gw.nodes[0]
    name, params = node["n"], node["params"]
    assert params["p"] is not goal
    text = "打开测试灯" if goal else "关闭测试灯"
    key = cfg["web_score_key_file"]
    score = dict(mode="advice", model="home-decision-9b", executed=False, lamp_name=name, power_before=not goal,
                 model_action="turn_on" if goal else "turn_off", inference_ms=19)
    context = lamp_context(cfg["actor"], cfg["thread"], msg, text)
    state = dict(power=params["p"], brightness_percent=params["l"], color_temperature_kelvin=params["ct"])
    row = dict(display_name=name, product_type=3, demo_lamp=True, online=True, state=state)
    room = dict(lamp_bindings={name: {"bound": True}}, devices=[row], absolute_lamp_power=True,
                observed_at=datetime.now(UTC).isoformat(timespec="milliseconds"))
    # The observation is an input to the score, including across a UTC second boundary.
    advice = sign(key, score, context, NAMED_LAMP)
    return dict(actor=cfg["actor"], thread=cfg["thread"], text=text, message=msg, advice=advice,
                baseline=list(bind_observation(key, room, advice))), room


@pytest.mark.parametrize("fault", ["none", "trace_rollback", "closure_failure"])
def test_single_power_trace_and_closure_durable_before_reply(baseline_bridge, monkeypatch, fault):
    import site_lamp_turn as site

    server, cfg, gw, _ = baseline_bridge
    first, _ = baseline_request(cfg, gw, "open", True)
    assert post_power(server, first)[2]["executed"] is True
    second, _ = baseline_request(cfg, gw, "close", False)
    connect = sqlite3.connect
    with contextlib.closing(connect(cfg["ledger"])) as db, db:
        site.create_supersession_table(db)
        if fault != "none":
            table = "field_readbacks" if fault == "trace_rollback" else "absolute_closures"
            db.execute(f"CREATE TRIGGER fail BEFORE INSERT ON {table} BEGIN SELECT RAISE(ROLLBACK, 'fault'); END")
    commits = []

    def instrument(path, *args, **kwargs):
        db = connect(path, *args, **kwargs)
        if str(path) == str(cfg["ledger"]):
            db.set_trace_callback(commits.append)
        return db

    monkeypatch.setattr(site.sqlite3, "connect", instrument)
    status, ack, raw = _post_power_raw(server, second)
    assert status == 200 and ack == "1"
    assert gw.mock_commands_sent == 2 and not gw.nodes[0]["params"]["p"]
    if fault == "closure_failure":
        assert raw == b""
    else:
        result = json.loads(raw)
        assert result["executed"] is True and "samples" not in result
    assert commits.count("COMMIT") == 1
    with contextlib.closing(connect(cfg["ledger"])) as db:
        closures = db.execute("SELECT message FROM absolute_closures").fetchall()
        samples = db.execute("SELECT samples FROM field_readbacks").fetchall()
    assert closures == ([] if fault == "closure_failure" else [("close",)])
    assert len(samples) == (1 if fault == "trace_rollback" else 2)
    if fault != "none":
        with contextlib.closing(connect(cfg["ledger"])) as db:
            db.execute("DROP TRIGGER fail")
    assert post_power(server, second)[2]["executed"] is True
    assert gw.mock_commands_sent == 2


@pytest.mark.parametrize("fault", ["none", "save", "brightness", "temperature"])
def test_scene_sample_precedes_save_but_cannot_finish_turn(baseline_bridge, monkeypatch, fault):
    import http.client
    import threading

    import site_lamp_turn as site

    server, cfg, gw, _ = baseline_bridge
    req, _ = baseline_request(cfg, gw, "scene-on", True)
    original = gw.respond

    def respond(request):
        result = original(request)
        if request["method"] == "gateway_set.prop" and fault in ("brightness", "temperature"):
            gw.nodes[0]["params"]["l" if fault == "brightness" else "ct"] += -1 if fault == "brightness" else 100
        return result

    monkeypatch.setattr(gw, "respond", respond)
    entered, release = threading.Event(), threading.Event()
    save = site.PowerRecords.save

    def hold(records):
        entered.set()
        if not release.wait(6) or fault == "save":
            raise sqlite3.OperationalError("save unavailable")
        save(records)

    monkeypatch.setattr(site.PowerRecords, "save", hold)
    headers = {"Authorization": "Bearer test-service", "Content-Type": "application/json",
               "X-Office-Observe-Power": "1", "X-Office-Observe-Sample": "1"}
    with contextlib.closing(http.client.HTTPConnection(*server.server_address, timeout=8)) as conn:
        conn.request("POST", "/absolute-lamp-turn", json.dumps(req).encode(), headers)
        response = conn.getresponse()
        assert response.status == 200 and response.getheader("X-Office-Power-Ack") == "1"
        assert response.getheader("Content-Type") == "application/x-ndjson"
        try:
            if fault in ("none", "save"):
                assert response.readline(4097) == b'{"stage":"power_sample"}\n'
                assert entered.wait(3)
        finally:
            release.set()
        raw = response.read()
        if fault == "save":
            assert raw == b""
        elif fault == "none":
            receipt = json.loads(raw)
            assert receipt["executed"] is receipt["power_after"] is True
            conn.request("POST", "/absolute-lamp-turn", json.dumps(req).encode(), headers)
            replay = conn.getresponse()
            assert replay.getheader("X-Office-Power-Ack") is None and json.loads(replay.read()) == receipt
        else:
            assert b"power_sample" not in raw
    assert gw.mock_commands_sent == 1


def post_power(server, body):
    status, ack, raw = _post_power_raw(server, body)
    return status, ack, json.loads(raw) if status == 200 else {}


def _post_power_raw(server, body):
    import http.client
    with contextlib.closing(http.client.HTTPConnection(*server.server_address, timeout=8)) as conn:
        conn.request("POST", "/absolute-lamp-turn", json.dumps(body).encode(),
                     {"Authorization": "Bearer test-service", "Content-Type": "application/json",
                      "X-Office-Observe-Power": "1"})
        response = conn.getresponse()
        ack = response.getheader("X-Office-Power-Ack")
        raw = response.read()
        return response.status, ack, raw


@pytest.mark.parametrize("fault", ["none", "reader", "host", "port", "target", "state"])
def test_last_live_node_reference_is_single_use_and_bound_to_the_check(monkeypatch, fault):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "packaging/office-windows"))
    import field_cli

    baseline = field_cli.SignedLampBaseline(None, {}, {}, [], lambda: True)
    reader = SimpleNamespace(host="localhost", port=2345)
    assert baseline.consume_checked_nodes(reader, "target", False) is None
    nodes = [{"id": 101}]
    baseline._checked = reader, (reader.host, reader.port), "target", False, nodes
    if fault == "reader":
        reader = copy.copy(reader)
    if fault == "host":
        reader.host = "127.0.0.1"
    if fault == "port":
        reader.port += 1
    result = baseline.consume_checked_nodes(reader, "other" if fault == "target" else "target", fault == "state")
    assert result is (nodes if fault == "none" else None)
    assert baseline.consume_checked_nodes(reader, "target", False) is None


def test_signed_readback_reuses_only_this_writes_socket_and_rechecks_actual_power(baseline_bridge, monkeypatch):
    from report_office_lamp_latency import report

    server, cfg, gateway, events = baseline_bridge
    answer = gateway.respond
    per_write = {}

    def stale_first(req):
        result = answer(req)
        if req["method"] == "gateway_get.node" and req["params"]["id"] == 101:
            seen = per_write.setdefault(gateway.mock_commands_sent, [])
            seen.append(req["id"])
            if len(seen) == 1:
                state = result["nodes"][0]["params"]
                state["p"] = not state["p"]
        return result

    monkeypatch.setattr(gateway, "respond", stale_first)
    for message, goal in [("on", True), ("off", False)]:
        req, _ = baseline_request(cfg, gateway, message, goal)
        status, ack, receipt = post_power(server, req)
        assert (status, ack) == (200, "1")
        assert receipt["gateway_ack"] is receipt["executed"] is True
        assert receipt["power_after"] is gateway.nodes[0]["params"]["p"] is goal
        assert post_power(server, req) == (200, None, receipt)
    assert gateway.mock_commands_sent == 2
    assert set(per_write) == {1, 2}
    # Even when the first hint is positive, require a third, independently
    # addressed node response paired with a fresh topology on this socket.
    assert all(ids == [ids[0], ids[0] + 2, ids[0] + 4] for ids in per_write.values())
    stats = report(Path(cfg["ledger"]))["post_ack_by_path"]
    assert stats["connect_poll"]["read_ms"] is None
    assert stats["unchanged"]["read_ms"]["n"] == stats["reuse"]["read_ms"]["n"] == 2
    assert not stats["unclassified"]


@pytest.mark.parametrize("fault", ["room", "power", "stale_id", "refusal", "offline"])
def test_first_hint_alone_cannot_confirm_a_change(baseline_bridge, monkeypatch, fault):
    server, cfg, gw, events = baseline_bridge
    answer = gw.respond
    replies = []

    def fault_after_write(req):
        result = answer(req)
        if req["method"] == "gateway_get.node" and req["params"]["id"] == 101:
            replies.append(req["id"])
            if len(replies) == 1:
                if fault == "stale_id":
                    result["id"] -= 1
                if fault == "refusal":
                    result["error"] = "refused"
                if fault == "offline":
                    result["nodes"][0]["o"] = False
            elif fault == "power" and len(replies) == 2:
                # A new state in the first hint is contradicted by the real check.
                result["nodes"][0]["params"]["p"] = False
        if replies and req["method"] == "gateway_get.topology" and fault == "room":
            for node in result["nodes"]:
                if node["id"] == 101:
                    node["roomid"] += 1
        return result

    monkeypatch.setattr(gw, "respond", fault_after_write)
    body, _ = baseline_request(cfg, gw, "early-change", True)
    status, ack, result = post_power(server, body)
    assert (status, ack) == (200, "1")
    one = ("gateway_get.node", 101)
    pair = [("gateway_get.topology", None), one]
    if fault == "power":
        assert result["executed"] is result["power_after"] is True
        assert events[3:] == ([one] + pair) * 2
        with contextlib.closing(sqlite3.connect(cfg["ledger"])) as con:
            rows = json.loads(con.execute("select samples from field_readbacks").fetchone()[0])
        assert [r["power"] for r in rows[3:]] == [False, True]
        assert all("probe_ms" in r and "reuse_ms" in r["readback_ms"] for r in rows[3:])
    else:
        assert result["executed"] is not True
        assert events[3:] == [one] + (pair if fault == "room" else [])
    assert post_power(server, body)[2].get("executed") == result.get("executed")
    assert gw.mock_commands_sent == 1


def test_signed_probe_waits_for_new_full_check_even_after_positive_hint(baseline_bridge, monkeypatch):
    from report_office_lamp_latency import report

    server, cfg, gw, events = baseline_bridge
    answer = gw.respond
    samples = []

    def changes(req):
        result = answer(req)
        if req["method"] == "gateway_get.node" and req["params"]["id"] == 101:
            samples.append(req["id"])
            # The first signal at 1250 ms is contradicted by a full read.
            result["nodes"][0]["params"]["p"] = len(samples) in (5, 7, 8)
        return result

    monkeypatch.setattr(gw, "respond", changes)
    req, _ = baseline_request(cfg, gw, "lag", True)
    status, ack, receipt = post_power(server, req)
    assert (status, ack) == (200, "1")
    assert receipt["gateway_ack"] is receipt["executed"] is receipt["power_after"] is True
    assert gw.mock_commands_sent == 1 and len(samples) == len(set(samples)) == 8
    pair = [("gateway_get.topology", None), ("gateway_get.node", 101)]
    assert events[3:] == pair[1:] * 3 + pair + (pair[1:] + pair) * 2
    with contextlib.closing(sqlite3.connect(cfg["ledger"])) as con:
        rows = json.loads(con.execute("select samples from field_readbacks").fetchone()[0])
    assert [row["power"] for row in rows[3:]] == [False] * 5 + [True]
    assert all("probe_ms" in row and "reuse_ms" in row["readback_ms"] for row in rows[-2:])
    assert rows[3]["prewrite_reference"] is True
    assert all("unchanged_ms" in row["readback_ms"] for row in rows[3:6])
    assert not any("prewrite_reference" in row for row in rows[4:])
    data = report(Path(cfg["ledger"]))["post_ack_by_path"]
    assert data["unchanged"]["read_ms"]["n"] == 3 and data["unclassified"] == 0
    assert post_power(server, req) == (200, None, receipt)
    assert gw.mock_commands_sent == 1


def test_signed_probe_shortens_late_gap_and_never_writes_twice(baseline_bridge, monkeypatch):
    server, cfg, gw, events = baseline_bridge
    answer = gw.respond
    samples = []

    def lag(req):
        result = answer(req)
        if req["method"] == "gateway_get.node" and req["params"]["id"] == 101:
            samples.append(req["id"])
            result["nodes"][0]["params"]["p"] = len(samples) >= 8
        return result

    monkeypatch.setattr(gw, "respond", lag)
    req, _ = baseline_request(cfg, gw, "slow", True)
    status, ack, receipt = post_power(server, req)
    assert (status, ack) == (200, "1")
    assert receipt["executed"] is receipt["power_after"] is True
    assert gw.mock_commands_sent == 1 and len(samples) == len(set(samples)) == 9
    with contextlib.closing(sqlite3.connect(cfg["ledger"])) as con:
        rows = json.loads(con.execute("select samples from field_readbacks").fetchone()[0])
    assert [row["power"] for row in rows[3:]] == [False] * 7 + [True]
    assert "probe_ms" in rows[-1] and "reuse_ms" in rows[-1]["readback_ms"]
    assert sum("unchanged_ms" in row["readback_ms"] for row in rows[3:]) == 6
    assert events[-3:] == [("gateway_get.node", 101), ("gateway_get.topology", None), ("gateway_get.node", 101)]


@pytest.mark.parametrize("case", ["earlier", "still_old", "contradiction", "timed_out", "prior_timeout", "slow_pair"])
def test_one_short_check_after_unchanged_two_second_pair(baseline_bridge, monkeypatch, case):
    """A negative hint or a timed-out read must leave the normal 2.25 s check intact."""
    server, cfg, gw, events = baseline_bridge
    answer = gw.respond
    nodes = []

    def lag(req):
        result = answer(req)
        if req["method"] == "gateway_get.node" and req["params"]["id"] == 101:
            nodes.append(req["id"])
            n = len(nodes)
            # The 9th node is paired with topology at 2 s. The 10th
            # is either a short hint or, on an unhealthy stream, the normal poll.
            if case == "prior_timeout" and n == 5:
                time.sleep(.12)
            if case == "slow_pair" and n == 9:
                time.sleep(.16)
            if case == "timed_out" and n == 10:
                time.sleep(.12)
            ready = n >= (11 if case == "still_old" else 10)
            result["nodes"][0]["params"]["p"] = ready and not (case == "contradiction" and n == 11)
        return result

    monkeypatch.setattr(gw, "respond", lag)
    body, _ = baseline_request(cfg, gw, "second-pair", True)
    status, ack, receipt = post_power(server, body)
    assert (status, ack, receipt["executed"], receipt["power_after"]) == (200, "1", True, True)
    assert gw.mock_commands_sent == 1
    assert events[-2:] == [("gateway_get.topology", None), ("gateway_get.node", 101)]
    with contextlib.closing(sqlite3.connect(cfg["ledger"])) as con:
        rows = json.loads(con.execute("select samples from field_readbacks").fetchone()[0])
    assert [r["power"] for r in rows[3:]] == [False] * (len(rows) - 4) + [True]
    starts = [r["elapsed_ms"] - r["read_ms"] - rows[2]["elapsed_ms"] for r in rows[3:]]
    assert sum(2124 <= ms < 2200 for ms in starts) == int(case in ("earlier", "still_old", "contradiction"))
    if case == "earlier":
        assert 2124 <= starts[-1] < 2200 and "probe_ms" in rows[-1]
    else:
        assert 2249 <= starts[-1] < 2400
    if case == "contradiction":
        assert "probe_ms" in rows[-2] and "reuse_ms" in rows[-2]["readback_ms"]
    if case in ("timed_out", "prior_timeout"):
        assert len(rows[2]["missed_probe_ms"]) == 1
    if case in ("timed_out", "contradiction"):
        assert set(rows[-1]["readback_ms"]) == {"connect_poll_ms"}
    assert len(nodes) == {"earlier": 11, "still_old": 12, "contradiction": 12,
                          "timed_out": 11, "prior_timeout": 11, "slow_pair": 11}[case]


@pytest.mark.parametrize("slot, node_number", [(1000, 4), (2000, 9)])
@pytest.mark.parametrize("case", ["late", "wrong_id", "refusal", "offline"])
def test_signed_slow_full_pair_keeps_next_slot_and_explicit_errors_stop(
    baseline_bridge, monkeypatch, slot, node_number, case,
):
    server, cfg, gw, events = baseline_bridge
    answer = gw.respond
    nodes = []

    def inject(req):
        result = answer(req)
        if req["method"] == "gateway_get.node" and req["params"]["id"] == 101:
            nodes.append(req["id"])
            if len(nodes) <= node_number:
                result["nodes"][0]["params"]["p"] = False
            if len(nodes) == node_number:
                if case == "late":
                    time.sleep(.38)
                elif case == "wrong_id":
                    result["id"] -= 1
                elif case == "refusal":
                    result["error"] = "refused"
                else:
                    result["nodes"][0]["o"] = False
        return result

    monkeypatch.setattr(gw, "respond", inject)
    body, _ = baseline_request(cfg, gw, "bounded-full-pair", True)
    status, ack, receipt = post_power(server, body)
    assert (status, ack, gw.mock_commands_sent) == (200, "1", 1)
    if case != "late":
        assert receipt["executed"] is not True
        assert len(nodes) == node_number
        return
    assert receipt["executed"] is receipt["gateway_ack"] is receipt["power_after"] is True
    assert len(nodes) == node_number + 1
    assert events[-4:] == [("gateway_get.topology", None), ("gateway_get.node", 101)] * 2
    with contextlib.closing(sqlite3.connect(cfg["ledger"])) as con:
        rows = json.loads(con.execute("select samples from field_readbacks").fetchone()[0])
    assert len(rows[2]["missed_probe_ms"]) == 1
    assert len(rows[3:]) == node_number
    assert set(rows[-1]["readback_ms"]) == {"connect_poll_ms"}
    start = rows[-1]["elapsed_ms"] - rows[-1]["read_ms"] - rows[2]["elapsed_ms"]
    assert slot + 249 <= start < slot + 350
    assert [r["power"] for r in rows[3:]] == [False] * (node_number - 1) + [True]


@pytest.mark.parametrize("fault", ["changed_room", "offline", "duplicate", "rejected", "stale_id"])
def test_late_probe_never_substitutes_for_room_validation(baseline_bridge, monkeypatch, fault):
    server, cfg, gw, events = baseline_bridge
    answer = gw.respond
    probes = []

    def invalid(req):
        result = answer(req)
        if req["method"] == "gateway_get.node" and req["params"]["id"] == 101:
            probes.append(req["id"])
            if len(probes) <= 2:
                result["nodes"][0]["params"]["p"] = False
            elif fault == "offline":
                result["nodes"][0]["o"] = False
            elif fault == "duplicate":
                result["nodes"] *= 2
            elif fault == "rejected":
                result["error"] = "refused"
            elif fault == "stale_id":
                result["id"] = probes[0]
        if len(probes) >= 3 and req["method"] == "gateway_get.topology" and fault == "changed_room":
            for row in result["nodes"]:
                if row["id"] == 101:
                    row["roomid"] += 1
        return result

    monkeypatch.setattr(gw, "respond", invalid)
    req, _ = baseline_request(cfg, gw, "invalid", True)
    status, ack, result = post_power(server, req)
    assert (status, ack) == (200, "1")
    assert result["executed"] is not True
    assert len(probes) == (4 if fault == "changed_room" else 3)
    assert post_power(server, req)[2].get("executed") is not True
    assert gw.mock_commands_sent == 1


@pytest.mark.parametrize("late", ["probe", "pair"])
def test_slow_intermediate_poll_never_stacks_retries_before_the_next_full_pair(baseline_bridge, monkeypatch, late):
    from report_office_lamp_latency import report

    server, cfg, gw, events = baseline_bridge
    answer = gw.respond
    requests = []

    def lag(req):
        result = answer(req)
        if req["method"] == "gateway_get.node" and req["params"]["id"] == 101:
            requests.append(req["id"])
            if len(requests) <= 4:
                result["nodes"][0]["params"]["p"] = False
            if len(requests) == (5 if late == "probe" else 6):
                time.sleep(0.32)  # force timeout on the intermediate socket
        return result

    monkeypatch.setattr(gw, "respond", lag)
    req, _ = baseline_request(cfg, gw, "timeout", True)
    status, ack, receipt = post_power(server, req)
    assert (status, ack, receipt["executed"], receipt["power_after"]) == (200, "1", True, True)
    assert gw.mock_commands_sent == 1 and len(requests) == (6 if late == "probe" else 7)
    assert events[-2:] == [("gateway_get.topology", None), ("gateway_get.node", 101)]
    with contextlib.closing(sqlite3.connect(cfg["ledger"])) as con:
        rows = json.loads(con.execute("select samples from field_readbacks").fetchone()[0])
    assert len(rows) == 8 and len(rows[2]["missed_probe_ms"]) == 1
    assert rows[2]["missed_probe_ms"][0] > 0
    assert [r["power"] for r in rows[3:]] == [False] * 4 + [True]
    assert set(rows[-1]["readback_ms"]) == {"connect_poll_ms"}
    start = rows[-1]["elapsed_ms"] - rows[-1]["read_ms"] - rows[2]["elapsed_ms"]
    assert start >= 1499
    assert report(Path(cfg["ledger"]))["missed_probe_ms"]["n"] == 1
    assert post_power(server, req) == (200, None, receipt)
    assert gw.mock_commands_sent == 1


@pytest.mark.parametrize("at", [1, 2, 6])
def test_early_node_timeout_forces_a_new_complete_read(baseline_bridge, monkeypatch, at):
    server, cfg, gw, events = baseline_bridge
    respond = gw.respond
    ids = []

    def slow(req):
        answer = respond(req)
        if req["method"] == "gateway_get.node" and req["params"]["id"] == 101:
            ids.append(req["id"])
            if len(ids) < at:
                answer["nodes"][0]["params"]["p"] = False
            elif len(ids) == at:
                time.sleep(0.32)
        return answer

    monkeypatch.setattr(gw, "respond", slow)
    body, _ = baseline_request(cfg, gw, "lost-hint", True)
    status, ack, result = post_power(server, body)
    assert (status, ack, result["executed"], result["power_after"]) == (200, "1", True, True)
    pair = [("gateway_get.topology", None), ("gateway_get.node", 101)]
    assert events[3:] == (pair[1:] * at if at <= 2 else pair[1:] * 3 + pair + pair[1:] * 2) + pair
    assert len(ids) == at + 1
    with contextlib.closing(sqlite3.connect(cfg["ledger"])) as con:
        rows = json.loads(con.execute("select samples from field_readbacks").fetchone()[0])
    assert len(rows[2]["missed_probe_ms"]) == 1
    assert set(rows[-1]["readback_ms"]) == {"connect_poll_ms"}
    assert [r["power"] for r in rows[3:]] == [False] * (at - 1) + [True]
    assert post_power(server, body) == (200, None, result)
    assert gw.mock_commands_sent == 1


@pytest.mark.parametrize("late", ["same", "different", "revoked", "expired", "disabled"])
def test_signed_power_can_claim_a_matching_hint_arriving_between_checks(
        baseline_bridge, monkeypatch, late):
    """The scheduled hint starts after claim missed, before inline preparation enters its lock."""
    server, cfg, gw, events = baseline_bridge
    identity = server.power_identity
    request, _ = baseline_request(cfg, gw, "selected", True)
    original, probes = identity.prepare, []
    reader = identity.monitor.prepare_power_reader

    def counted():
        probes.append(True)
        return reader()

    def race(message, active):
        # Publish exactly one real private-pipe marker between the two calls.
        assert original("another" if late == "different" else message, active)
        if late == "revoked":
            server.config_path.write_text(json.dumps({**cfg, "expires_at": 0}))
        if late == "disabled":
            identity.setting.write_bytes(identity.expected)
        prepared = original(message, active)
        assert not prepared
        if late == "expired":
            # Expire the already prepared marker, without sleeping in the HTTP handler.
            with identity.lock:
                key, started, pending = identity.slot
                identity.slot = key, started - 1, pending
        return prepared

    monkeypatch.setattr(identity.monitor, "prepare_power_reader", counted)
    monkeypatch.setattr(identity, "prepare", race)
    status, ack, result = post_power(server, request)
    assert probes == [True]
    if late == "same":
        assert (status, ack) == (200, "1")
        assert result["executed"] is result["gateway_ack"] is result["power_after"] is True
        assert [method for method, _ in events] == [
            "gateway_get.topology", "gateway_get.node", "gateway_set.prop",
            "gateway_get.node", "gateway_get.topology", "gateway_get.node",
        ]
        assert gw.mock_commands_sent == 1
    else:
        assert (status, ack) == (403, None)
        assert gw.mock_commands_sent == 0 and not events
        if late == "different":
            assert identity.slot[0] == "another"


def test_transition_trial_is_scoped_and_expires(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "packaging/office-windows"))
    import field_cli

    path = tmp_path / "test-site.json"
    marker = tmp_path / "lamp-transition.txt"
    scope = "a" * 64
    start = 1_800_000_000
    raw = f"instant-primary-v1 {scope} {start}".encode()
    assert not field_cli._instant_primary(path, scope, start)
    for bad in (raw + b"\n", raw[:-1], raw + b"0", raw[:-1] + b"x", raw.replace(b"primary", b"other")):
        marker.write_bytes(bad)
        assert not field_cli._instant_primary(path, scope, start)
    marker.write_bytes(raw)
    assert not field_cli._instant_primary(path, None, start)
    assert not field_cli._instant_primary(path, "b" * 64, start)
    assert not field_cli._instant_primary(path, scope, start - 0.01)
    assert field_cli._instant_primary(path, scope, start)
    assert field_cli._instant_primary(path, scope, start + 179.99)
    assert not field_cli._instant_primary(path, scope, start + 180)


def test_primary_transition_trial_does_not_change_replay_or_confirmation(baseline_bridge, tmp_path, monkeypatch):
    import field_cli

    server, cfg, gw, _ = baseline_bridge
    scope = field_cli.registration_scope(cfg)
    marker = tmp_path / "lamp-transition.txt"
    original = gw.respond
    writes = []

    def record(request):
        if request["method"] == "gateway_set.prop":
            writes.append(copy.deepcopy(request["nodes"]))
        return original(request)

    monkeypatch.setattr(gw, "respond", record)
    for i, (setting, goal) in enumerate([("valid", True), ("valid", False), ("expired", True),
                                         ("other", False), (None, True), (None, False)]):
        if setting:
            stamp = int(time.time()) - (200 if setting == "expired" else 0)
            key = scope if setting != "other" else "b" * 64
            marker.write_bytes(f"instant-primary-v1 {key} {stamp}".encode())
        elif marker.exists():
            marker.unlink()
        request, _ = baseline_request(cfg, gw, f"fade-{i}", goal)
        status, ack, receipt = post_power(server, request)
        assert (status, ack) == (200, "1")
        assert receipt["executed"] is receipt["gateway_ack"] is True
        assert receipt["power_after"] is gw.nodes[0]["params"]["p"] is goal
        expected = {"id": 101, "nt": 2, "set": {"p": goal}}
        if setting == "valid":
            expected["duration"] = 0
        assert writes[-1] == [expected]
        assert post_power(server, request) == (200, None, receipt)
        assert len(writes) == gw.mock_commands_sent == i + 1
        with contextlib.closing(sqlite3.connect(cfg["ledger"])) as db:
            rows = json.loads(db.execute("SELECT samples FROM field_readbacks ORDER BY rowid DESC LIMIT 1").fetchone()[0])
        assert rows[0]["event"] == "signed_baseline" and rows[1]["power"] is not goal
        assert rows[2]["event"] == "write_reply" and rows[2]["ack"] is True
        assert rows[2].get("transition_ms") == (0 if setting == "valid" else None)
        assert rows[-1]["power"] is goal and "unchanged_ms" not in rows[-1]["readback_ms"]


def test_signed_lamp_http_native_pipe_and_replay(baseline_bridge, monkeypatch):
    from report_office_lamp_latency import report

    server, config, gateway, events = baseline_bridge
    ids = []
    respond = gateway.respond

    def record_ids(request):
        ids.append(request["id"])
        return respond(request)

    monkeypatch.setattr(gateway, "respond", record_ids)
    topology, full, one = ("gateway_get.topology", None), ("gateway_get.node", 0), ("gateway_get.node", 101)
    for msg, goal in [("first", True), ("second", False)]:
        events.clear()
        ids.clear()
        if goal:
            assert server.power_identity.prepare(msg, lambda: True)
        req, _ = baseline_request(config, gateway, msg, goal)
        status, ack, receipt = post_power(server, req)
        assert (status, ack) == (200, "1"), receipt
        assert receipt["gateway_ack"] is receipt["executed"] is True
        assert receipt["power_after"] is gateway.nodes[0]["params"]["p"] is goal
        assert len(events) == 6 and events[:2] == [topology, full]
        assert 2 <= ids[1] < 32768 <= ids[0] < 65536
        assert events[2][0] == "gateway_set.prop" and events[3:] == [one, topology, one]
        events.clear()
        assert post_power(server, req) == (200, None, receipt)
        assert len(events) == 2 and set(events) == {topology, full}
    assert gateway.mock_commands_sent == 2
    with contextlib.closing(sqlite3.connect(config["ledger"])) as con:
        samples = [json.loads(row[0]) for row in con.execute("select samples from field_readbacks")]
    assert len(samples) == 2 and all(rows[1]["preconnected"] is True for rows in samples)
    report_data = report(Path(config["ledger"]))
    assert report_data["acknowledged"] == 2 and report_data["excluded"] == 0
    assert report_data["initial_read_ms"] is None and report_data["baseline_verify_ms"]["n"] == 2
    assert report_data["pre_send_recheck_ms"]["n"] == report_data["post_ack_read_ms"]["n"] == 2


@pytest.mark.parametrize("fault", ["tag", "age", "wrong_turn", "no_marker", "no_probe", "power", "kelvin", "name",
                                   "offline", "duplicate", "brightness", "expired_grant", "revoke_at_read",
                                   "queued_topology"])
def test_signed_lamp_bridge_fails_before_send(baseline_bridge, fault, tmp_path, monkeypatch):
    from datetime import UTC, datetime, timedelta

    from lamp_score_receipt import signature

    server, cfg, gw, events = baseline_bridge
    req, _ = baseline_request(cfg, gw, "before", True)
    if fault == "tag":
        req["baseline"][1] = "0" * 64
    if fault == "age":
        req["baseline"][0]["observed_at"] = (datetime.now(UTC) - timedelta(seconds=4)).isoformat()
        req["baseline"][1] = signature(cfg["web_score_key_file"], req["baseline"][0],
                                      b"residential.named-lamp.baseline.v1\0")
    if fault == "wrong_turn":
        req["advice"] = baseline_request(cfg, gw, "different", True)[0]["advice"]
        req["message"] = "different"
    if fault == "no_marker":
        (tmp_path / "lamp-baseline.txt").write_bytes(b"wrong registration")
    if fault == "no_probe":
        server.power_identity.claim = lambda *args: None
    if fault == "power":
        gw.nodes[0]["params"]["p"] = True
    if fault == "brightness":
        gw.nodes[0]["params"]["l"] += 1
    if fault == "kelvin":
        gw.nodes[0]["params"]["ct"] += 1
    if fault == "offline":
        gw.nodes[0]["o"] = False
    if fault == "name":
        gw.nodes[0]["n"] = "另一盏灯"
    if fault == "duplicate":
        gw.nodes[1]["n"] = gw.nodes[0]["n"]
    if fault == "expired_grant":
        server.config_path.write_text(json.dumps({**cfg, "expires_at": 0}))
    if fault == "queued_topology":
        answer = gw.respond

        def old_reply(request):
            result = answer(request)
            if request["method"] == "gateway_get.topology":
                result["id"] = 1
            return result

        monkeypatch.setattr(gw, "respond", old_reply)
    if fault == "revoke_at_read":
        answer = gw.respond

        def revoke(request):
            if request["method"] == "gateway_get.node":
                (tmp_path / "lamp-baseline.txt").write_bytes(b"revoked")
            return answer(request)

        monkeypatch.setattr(gw, "respond", revoke)
    status, ack, result = post_power(server, req)
    assert status == 403 or status == 200 and result["status"] == "pending_reconciliation"
    assert ack is None and not result.get("executed") and gw.mock_commands_sent == 0
    assert all(method.startswith("gateway_get.") for method, _ in events)
    if fault == "queued_topology":
        assert events == [("gateway_get.topology", None)]


@pytest.mark.parametrize("use_baseline", [False, True])
@pytest.mark.parametrize("staggered", [False, True])
def test_candidate_group_plugin_to_resident_field(lamp_group, baseline_bridge, tmp_path, use_baseline,
                                                   monkeypatch, staggered):
    """Real web signing and response parsing over the resident service, with a synthetic gateway."""
    python = os.environ.get("LDM_MOSSWORK_PYTHON")
    folder = os.environ.get("LDM_OFFICE_LAMP_PLUGIN")
    if not (python and folder):
        pytest.skip("Set LDM_MOSSWORK_PYTHON and LDM_OFFICE_LAMP_PLUGIN for paired web/field acceptance")
    from site_lamp_status import named_lamps

    server, cfg, gateway, wire = baseline_bridge
    _, lamps, payload, _, _, _ = lamp_group
    if staggered:
        respond = gateway.respond
        pending = False

        def one_late(frame):
            nonlocal pending
            reply = respond(frame)
            if frame["method"] == "gateway_set.prop":
                pending = True
            elif pending and frame["method"] == "gateway_get.node":
                last = [node for node in reply["nodes"] if node["pt"] == 3][-1]
                last["params"]["p"] = not last["params"]["p"]
                pending = False
            return reply

        monkeypatch.setattr(gateway, "respond", one_late)
    server.read_named_lamps = lambda c: named_lamps(c, reader=gateway.reader())
    policy = dict(actor=cfg["actor"], thread=cfg["thread"], service_key="test-service",
                  host="127.0.0.1", port=server.server_port, web_score_key_file=cfg["web_score_key_file"])
    env = dict(os.environ, LOCALAPPDATA=str(tmp_path), PYTHONUTF8="1")
    if packages := os.environ.get("LDM_MOSSWORK_PACKAGES"):
        env["PYTHONPATH"] = packages
    code = """
import importlib.util, json, sys, os
from pathlib import Path
folder = Path(os.environ["LDM_OFFICE_LAMP_PLUGIN"])
spec = importlib.util.spec_from_file_location("group_web", folder / "main.py", submodule_search_locations=[str(folder)])
plugin = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = plugin
spec.loader.exec_module(plugin)
# The test HTTP listener uses an ephemeral port. The web suite tests real opt-in markers.
from datetime import UTC, datetime
plugin._baseline_enabled = lambda p, *, group: group and p["host"] == "127.0.0.1"
for operation, sample in json.load(sys.stdin):
    events = []
    if sample is not None:
        operation[-1]["observed_at"] = sample["observed_at"] = datetime.now(UTC).isoformat()
    result = plugin.dispatch_lamp_group(*operation, on_ack=lambda: events.append("ack"), observation=sample,
                                        on_partial=lambda: events.append("partial"))
    print(json.dumps([events, [m["status"] for m in result]]))
"""
    operations = []
    for message, goal in (("open", True), ("unchanged", True), ("restore", False)):
        req = payload(message, goal)
        advice = req["advice"]
        for member in advice["members"]:
            member["before"] = message != "open"
        sample, scored = _group_observation(lamps, req)
        operations.append([[policy, message, req["text"], advice["members"], dict(advice, **scored)],
                           sample if use_baseline else None])
    result = subprocess.run([python, "-B", "-c", code], env=env, input=json.dumps(operations),
                            stdout=subprocess.PIPE, encoding="utf-8", timeout=60, check=True,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    changed = [["ack", "partial"] if staggered else ["ack"], ["power_observed"] * 4]
    assert [json.loads(line) for line in result.stdout.splitlines()] == [
        changed, [[], ["already_at_state"] * 4], changed]
    assert gateway.mock_commands_sent == 2 and all(not n["params"]["p"] for n in lamps)
    # Three requests, two writes. Each write requires a further independent pair.
    polls = (5 if use_baseline else 8) + (2 if staggered else 0)
    assert sum(k == "gateway_get.topology" for k, _ in wire) == polls
    assert sum(k == "gateway_get.node" for k, _ in wire) == polls


def test_candidate_plugin_http_to_resident_field(baseline_bridge, tmp_path):
    """Use the candidate web checkout and its own MossWork runtime against a disposable loopback service."""
    python = os.environ.get("LDM_MOSSWORK_PYTHON")
    folder = os.environ.get("LDM_OFFICE_LAMP_PLUGIN")
    if not (python and folder):
        pytest.skip("Set LDM_MOSSWORK_PYTHON and LDM_OFFICE_LAMP_PLUGIN for paired web/field acceptance")
    server, cfg, gateway, events = baseline_bridge
    port = server.server_port
    status = tmp_path / "LocalDecisionModels" / "OfficeGateway"
    status.mkdir(parents=True)
    (status / "status.json").write_text(json.dumps({
        **cfg["target"], "actor": cfg["actor"], "thread": cfg["thread"],
        "status_key_file": cfg["owner_token_file"], "port": port,
    }))
    policy = dict(actor=cfg["actor"], thread=cfg["thread"], service_key="test-service",
                  host="127.0.0.1", port=port, web_score_key_file=cfg["web_score_key_file"],
                  status=dict(host="127.0.0.1", port=port, service_key=Path(cfg["owner_token_file"]).read_text()),
                  room_lamp_control=True)
    binding = tmp_path / "binding.json"
    binding.write_text(json.dumps(policy))
    env = dict(os.environ, MOSSWORK_LAMP_BINDING=str(binding), LOCALAPPDATA=str(tmp_path), PYTHONUTF8="1")
    # The portable server has its own interpreter and binary dependencies.
    # Never put those on the native field worker's import path.
    if packages := os.environ.get("LDM_MOSSWORK_PACKAGES"):
        env["PYTHONPATH"] = packages
    code = """
import importlib.util, json, sys, os
from pathlib import Path
from types import SimpleNamespace

folder = Path(os.environ["LDM_OFFICE_LAMP_PLUGIN"])
spec = importlib.util.spec_from_file_location("web_fixture", folder / "main.py", submodule_search_locations=[str(folder)])
plugin = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = plugin
spec.loader.exec_module(plugin)
policy = plugin._load_binding()
# Only eligibility is injected: production markers deliberately require a fixed port.
plugin._baseline_enabled = lambda p: p == policy
progress = []
request = SimpleNamespace(runtime=SimpleNamespace(stream_writer=progress.append))
print("ready", flush=True)
for line in sys.stdin:
    msg, text, goal, room = json.loads(line)
    result = dict(mode="advice", model="home-decision-9b", executed=False, inference_ms=19,
                  action="turn_on" if goal else "turn_off")
    progress.clear()
    reply = plugin.room_power_turn(request, policy, msg, text, [], room, room["devices"][0], result, goal, {}, direct=True)
    message = reply.result[0]
    print(json.dumps([progress, message.additional_kwargs.get("room_power_event"), message.content]), flush=True)
"""
    with subprocess.Popen([python, "-B", "-u", "-c", code], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          encoding="utf-8", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as child:
        try:
            assert child.stdout.readline().strip() == "ready"
            for msg, goal in [("one", True), ("two", False)]:
                req, room = baseline_request(cfg, gateway, msg, goal)
                events.clear()
                child.stdin.write(json.dumps([msg, req["text"], goal, room]) + "\n")
                child.stdin.flush()
                progress, event, content = json.loads(child.stdout.readline())
                assert progress == [{"kind": "device_progress", "stage": "power_ack"}], content
                assert event[0] == "power" and event[2:] == [not goal, goal]
                assert len(events) == 6 and events[2][0] == "gateway_set.prop"
                assert events[:2] == [("gateway_get.topology", None), ("gateway_get.node", 0)]
                assert events[3:] == [("gateway_get.node", 101), ("gateway_get.topology", None),
                                      ("gateway_get.node", 101)]
                assert gateway.nodes[0]["params"]["p"] is goal
                assert '"status": "power_observed"' in content
        finally:
            child.stdin.close()
            child.wait(timeout=10)
    assert child.returncode == 0 and gateway.mock_commands_sent == 2


def test_expired_second_probe_keeps_replay_closed_but_allows_the_next_turn(baseline_bridge, tmp_path):
    server, cfg, gw, events = baseline_bridge
    req, _ = baseline_request(cfg, gw, "expired-reader", True)
    failure = tmp_path / "fail-second-check"
    failure.touch()
    status, ack, result = post_power(server, req)
    assert status == 200 and ack is None and result["executed"] is None
    assert not events
    failure.unlink()
    assert post_power(server, req)[1] is None and gw.mock_commands_sent == 0
    with sqlite3.connect(tmp_path / "policy/state/trials.sqlite") as db:
        assert db.execute("SELECT phase, attempts FROM trials").fetchall() == [("superseded", 0)]
    for msg, goal in [("fresh", True), ("restore", False)]:
        req, _ = baseline_request(cfg, gw, msg, goal)
        status, ack, result = post_power(server, req)
        assert (status, ack, result["power_after"]) == (200, "1", goal)
    assert gw.mock_commands_sent == 2 and gw.nodes[0]["params"]["p"] is False


@pytest.mark.parametrize("case, probe_index, due_ms", [
    ("changed", 13, 2625), ("changed", 15, 2875), ("changed", 17, 3125),
    ("unchanged", 17, 3250), ("slow", 13, 2750), ("contradiction", 13, 2750),
    ("stale_id", 13, None), ("rejected", 15, None), ("changed_room", 17, None),
])
def test_late_single_lamp_hints_require_fresh_pairs_and_keep_regular_slots(
    baseline_bridge, monkeypatch, case, probe_index, due_ms,
):
    server, cfg, gw, events = baseline_bridge
    gw.requests_per_connection = 48
    original = gw.respond
    nodes = []

    def lag(req):
        result = original(req)
        if req["method"] == "gateway_get.node" and req["params"]["id"] == 101:
            nodes.append(req["id"])
            index = len(nodes)
            if index < probe_index or (index == probe_index and case == "unchanged"):
                result["nodes"][0]["params"]["p"] = False
            if index == probe_index:
                if case == "slow":
                    time.sleep(.12)
                elif case == "stale_id":
                    result["id"] = nodes[0]
                elif case == "rejected":
                    result["error"] = "refused"
            if index == probe_index + 1 and case == "contradiction":
                result["nodes"][0]["params"]["p"] = False
        if case == "changed_room" and len(nodes) == probe_index and req["method"] == "gateway_get.topology":
            for row in result["nodes"]:
                if row["id"] == 101:
                    row["roomid"] += 1
        return result

    monkeypatch.setattr(gw, "respond", lag)
    body, _ = baseline_request(cfg, gw, "after-two-and-half", True)
    status, ack, receipt = post_power(server, body)
    assert (status, ack, gw.mock_commands_sent) == (200, "1", 1)
    assert len(set(nodes)) == len(nodes)
    if due_ms is None:
        assert receipt["executed"] is not True
        assert len(nodes) == probe_index + int(case == "changed_room")
        return
    assert receipt["executed"] is receipt["power_after"] is True
    assert events[-2:] == [("gateway_get.topology", None), ("gateway_get.node", 101)]
    with contextlib.closing(sqlite3.connect(cfg["ledger"])) as db:
        rows = json.loads(db.execute("select samples from field_readbacks").fetchone()[0])
    ack_time = rows[2]["elapsed_ms"]
    starts = [r["elapsed_ms"] - r["read_ms"] - ack_time for r in rows[3:]]
    assert all(any(t - 1 <= v < t + 70 for v in starts) for t in range(2500, due_ms, 250))
    assert due_ms - 1 <= starts[-1] < due_ms + 70
    assert all(r["power"] is False for r in rows[3:-1])
    assert "unchanged_ms" not in rows[-1]["readback_ms"]
    if case == "changed":
        assert "probe_ms" in rows[-1]
    if case == "slow":
        assert len(rows[2]["missed_probe_ms"]) == 1
    if case in ("slow", "contradiction"):
        assert set(rows[-1]["readback_ms"]) == {"connect_poll_ms"}
    assert post_power(server, body) == (403, None, {})
    assert gw.mock_commands_sent == 1


def test_late_probe_does_not_confirm_across_a_closed_gateway_stream(baseline_bridge, monkeypatch):
    """The original mock closes after 16 replies, between the hint and its full pair."""
    server, cfg, gw, events = baseline_bridge
    assert gw.requests_per_connection == 16
    original = gw.respond
    nodes = []

    def respond(req):
        result = original(req)
        if req["method"] == "gateway_get.node" and req["params"]["id"] == 101:
            nodes.append(req["id"])
            if len(nodes) < 13:
                result["nodes"][0]["params"]["p"] = False
        return result

    monkeypatch.setattr(gw, "respond", respond)
    body, _ = baseline_request(cfg, gw, "limited-stream", True)
    status, ack, receipt = post_power(server, body)
    assert (status, ack, receipt["executed"], gw.mock_commands_sent) == (200, "1", True, 1)
    assert len(nodes) == len(set(nodes)) == 14
    assert events[-2:] == [("gateway_get.topology", None), ("gateway_get.node", 101)]
    with contextlib.closing(sqlite3.connect(cfg["ledger"])) as db:
        rows = json.loads(db.execute("select samples from field_readbacks").fetchone()[0])
    assert len(rows[2]["missed_probe_ms"]) == 1
    start = rows[-1]["elapsed_ms"] - rows[-1]["read_ms"] - rows[2]["elapsed_ms"]
    assert 2749 <= start < 2820
    assert set(rows[-1]["readback_ms"]) == {"connect_poll_ms"}
    assert all(r["power"] is False for r in rows[3:-1])


@pytest.mark.parametrize("case, index, expected_ms", [
    ("change", 5, 1125), ("change", 7, 1375), ("unchanged", 7, 1500),
    ("change", 9, 1625), ("change", 15, 2375), ("stale_id", 15, None),
    ("wrong_room", 9, None), ("old_marker", 5, 1250),
    ("slow", 5, 1250), ("mismatch", 5, 1250), ("stale_id", 5, None),
    ("rejected", 7, None), ("wrong_room", 7, None), ("wrong_scope", 5, 1250),
])
def test_signed_midpoints_need_a_full_pair_and_do_not_move_other_checks(
    baseline_bridge, tmp_path, monkeypatch, case, index, expected_ms,
):
    import field_cli

    server, cfg, gw, events = baseline_bridge
    scope = field_cli.registration_scope(cfg) if case != "wrong_scope" else "c" * 64
    version = 1 if case == "old_marker" else 2
    (tmp_path / "lamp-readback.txt").write_bytes(f"midpoints-v{version} {scope}".encode())
    if index == 15:
        assert gw.requests_per_connection == 16
        gw.requests_per_connection = 48
    original = gw.respond
    nodes = []

    def reply(req):
        value = original(req)
        if req["method"] == "gateway_get.node" and req["params"]["id"] == 101:
            nodes.append(req["id"])
            n = len(nodes)
            if n < index or (n == index and case == "unchanged") or (n == index + 1 and case == "mismatch"):
                value["nodes"][0]["params"]["p"] = False
            if n == index:
                if case == "slow":
                    time.sleep(.12)
                elif case == "stale_id":
                    value["id"] = nodes[0]
                elif case == "rejected":
                    value["error"] = "refused"
        if case == "wrong_room" and len(nodes) == index and req["method"] == "gateway_get.topology":
            for row in value["nodes"]:
                if row["id"] == 101:
                    row["roomid"] += 1
        return value

    monkeypatch.setattr(gw, "respond", reply)
    body, _ = baseline_request(cfg, gw, "midpoint", True)
    status, ack, receipt = post_power(server, body)
    assert (status, ack, gw.mock_commands_sent) == (200, "1", 1)
    assert len(set(nodes)) == len(nodes)
    if expected_ms is None:
        assert receipt["executed"] is not True
        assert len(nodes) == index + int(case == "wrong_room")
        return
    assert receipt["executed"] is receipt["power_after"] is True
    assert events[-2:] == [("gateway_get.topology", None), ("gateway_get.node", 101)]
    with contextlib.closing(sqlite3.connect(cfg["ledger"])) as db:
        rows = json.loads(db.execute("select samples from field_readbacks").fetchone()[0])
    starts = [r["elapsed_ms"] - r["read_ms"] - rows[2]["elapsed_ms"] for r in rows[3:]]
    for slot in range(250, expected_ms, 250):
        assert any(slot - 1 <= t < slot + 70 for t in starts)
    assert expected_ms - 1 <= starts[-1] < expected_ms + 70
    assert all(r["power"] is False for r in rows[3:-1])
    assert "unchanged_ms" not in rows[-1]["readback_ms"]
    if case == "change":
        assert rows[-1]["late_slot_ms"] == expected_ms and "probe_ms" in rows[-1]
        assert [row["late_slot_ms"] for row in rows if "late_slot_ms" in row] == [
            slot for slot in (1125, 1375, 1625, 2375) if slot <= expected_ms
        ]
    if case in ("old_marker", "wrong_scope"):
        assert all("late_slot_ms" not in row for row in rows)
    if case == "slow":
        assert len(rows[2]["missed_probe_ms"]) == 1
    if case in ("slow", "mismatch"):
        assert set(rows[-1]["readback_ms"]) == {"connect_poll_ms"}
    # A re-submission after 2.375 s has an expired signed room observation.
    if expected_ms == 2375:
        assert post_power(server, body) == (403, None, {})
    else:
        assert post_power(server, body) == (200, None, receipt)
    assert gw.mock_commands_sent == 1


@pytest.mark.parametrize("at_node, next_ms", [(9, 1750), (15, 2500), (19, 3000)])
def test_interrupted_signed_hint_resumes_at_next_regular_pair(
    baseline_bridge, tmp_path, monkeypatch, at_node, next_ms,
):
    import field_cli

    server, cfg, gw, events = baseline_bridge
    scope = field_cli.registration_scope(cfg)
    (tmp_path / "lamp-readback.txt").write_bytes(f"midpoints-v2 {scope}".encode())
    # Emulate a healthy long-lived socket until one specific late hint times out.
    assert gw.requests_per_connection == 16
    gw.requests_per_connection = 48
    original = gw.respond
    seen = []

    def delayed(req):
        reply = original(req)
        if req["method"] == "gateway_get.node" and req["params"]["id"] == 101:
            seen.append(req["id"])
            if len(seen) < at_node:
                reply["nodes"][0]["params"]["p"] = False
            if len(seen) == at_node:
                time.sleep(0.120)  # A late positive reply cannot establish success.
        return reply

    monkeypatch.setattr(gw, "respond", delayed)
    body, _ = baseline_request(cfg, gw, "interrupted-check", True)
    status, ack, receipt = post_power(server, body)
    assert (status, ack, receipt["executed"], receipt["power_after"]) == (200, "1", True, True)
    assert len(seen) == len(set(seen)) == at_node + 1
    assert events[-2:] == [("gateway_get.topology", None), ("gateway_get.node", 101)]
    with contextlib.closing(sqlite3.connect(cfg["ledger"])) as db:
        rows = json.loads(db.execute("select samples from field_readbacks").fetchone()[0])
    assert len(rows[2]["missed_probe_ms"]) == 1
    assert all(row["power"] is False for row in rows[3:-1])
    final = rows[-1]
    start = final["elapsed_ms"] - final["read_ms"] - rows[2]["elapsed_ms"]
    assert next_ms - 1 <= start < next_ms + 70
    assert set(final["readback_ms"]) == {"connect_poll_ms"} and final["power"] is True
    assert "late_slot_ms" not in final
    assert post_power(server, body) == ((403, None, {}) if next_ms > 2000 else (200, None, receipt))
    assert gw.mock_commands_sent == 1
