"""Exercise the packaged field wrapper with the exact reviewed native release and a fake LAN."""
import contextlib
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


@pytest.fixture
def office(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    for folder in ("scripts", "plugins/office-lamp", "packaging/office-windows"):
        monkeypatch.syspath_prepend(str(root / folder))
    import field_cli
    from lamp_score_receipt import NAMED_LAMP, lamp_context, sign
    from site_field_process import NAMED_LAMP_RELEASE
    from site_lamp_turn import absolute_lamp_turn, device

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

        def run_native(command, *, input, capture_output, timeout):
            out, trace = io.StringIO(), io.StringIO()
            with monkeypatch.context() as m, contextlib.redirect_stdout(out), contextlib.redirect_stderr(trace):
                m.setattr(sys, "stdin", io.StringIO(input.decode()))
                code = field_cli.run(field, command[len(cfg["lamp_cli"]):], overlap_initial_read=True)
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
            return absolute_lamp_turn(cfg, req, call_device, lambda: True, read=read)

        def legacy(action, **kw):
            return field.lamp_command(token, action, **kw)
        legacy.config, legacy.call = cfg, call_device
        yield gateway, turn, legacy, policy_root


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
        assert rows[sent - 1]["power"] is not goal and rows[-1]["power"] is goal
        assert all(0 <= row["read_ms"] <= row["elapsed_ms"] for row in rows if row["event"] == "read")
    assert gw.nodes[0]["params"]["p"] is True
    assert turn("a", "另一条请求", True, "turn_off")["executed"] is None and gw.mock_commands_sent == 2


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


def test_pending_native_write_cannot_be_superseded(office):
    gw, turn, legacy, directory = office
    gw.nodes[0]["params"]["p"] = True
    trial = legacy("prepare", power=False)["trial_id"]
    with sqlite3.connect(directory / "state/trials.sqlite") as db:
        db.execute("UPDATE trials SET phase='applying', attempts=1 WHERE id=?", (trial,))
    assert turn("test", "请熄灯", True, "turn_off")["executed"] is None
    assert gw.nodes[0]["params"]["p"] is True and gw.mock_commands_sent == 0

def test_regular_open_after_absolute_off_still_supports_undo(office):
    from site_lamp_turn import run_turn, RESTORE_REQUEST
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
