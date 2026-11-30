import importlib.util
import time
from pathlib import Path

import pytest

from ldm.home_mock import MockGateway

spec = importlib.util.spec_from_file_location(
    "site_lamp", Path(__file__).resolve().parents[1] / "scripts/site_lamp_turn.py"
)
site = importlib.util.module_from_spec(spec)
spec.loader.exec_module(site)


def test_fixture_power_survives_a_second_request_and_readback():
    fixture_spec = importlib.util.spec_from_file_location(
        "office_lamp_fixture", Path(__file__).resolve().parents[1] / "scripts/office_lamp_fixture.py"
    )
    module = importlib.util.module_from_spec(fixture_spec)
    fixture_spec.loader.exec_module(module)
    with MockGateway() as gateway:
        cli = module.LampFixture(gateway)
        trial = cli({}, "prepare", "on")
        assert trial["restore_power"] == "off" and gateway.mock_commands_sent == 0
        assert cli({}, "apply", "--confirm", trial["trial_id"])["last_write_acknowledged"] is True
        next_read = cli({}, "prepare", "on")
        assert next_read["status"] == "no_change" and next_read["restore_power"] == "on"
        assert gateway.mock_commands_sent == 1


@pytest.mark.parametrize(
    ("before", "action", "fail", "status", "writes"),
    [
        (False, "turn_on", False, "applied", 1),
        (True, "keep", False, "already_on", 0),
        (False, "keep", False, "action_held", 0),
        (True, "turn_on", False, "action_held", 0),
        (False, "turn_on", True, "pending_reconciliation", 1),
    ],
)
def test_single_approved_turn(tmp_path, before, action, fail, status, writes):
    cfg = dict(
        actor="5",
        thread="conversation",
        grant="single",
        expires_at=time.time() + 120,
        ledger=tmp_path / "ledger.sqlite",
        environment="fixture",
    )
    req = dict(actor="5", thread="conversation", message="m1", text="打开办公室演示灯")
    calls = []

    def device(_cfg, *args):
        calls.append(args[0])
        apply = args[0] == "apply"
        if apply and fail:
            raise TimeoutError
        return dict(
            trial_id="test",
            requested_power="on",
            restore_power="on" if before else "off",
            status="applied" if apply else ("no_change" if before else "prepared"),
            confirmation_expires_at_unix=time.time() + 40,
            write_attempts_upper_bound=int(apply),
            last_write_acknowledged=apply,
        )

    def score(_cfg, text, power):
        calls.append("score")
        assert power is before and text == req["text"]
        return dict(model_action=action, inference_ms=1)

    with pytest.raises(PermissionError):
        site.run_turn(cfg, {**req, "actor": "other"}, device, score)
    receipt = site.run_turn(cfg, req, device, score)
    assert receipt["status"] == status
    assert site.run_turn(cfg, req, device, score) == receipt
    with pytest.raises(PermissionError):
        site.run_turn(cfg, {**req, "message": "m2"}, device, score)
    assert calls == ["prepare", "score"] + ["apply"] * writes


@pytest.mark.parametrize("lost_receipt", [False, True])
def test_restore_original_trial_once_even_if_reply_is_lost(tmp_path, lost_receipt):
    module_spec = importlib.util.spec_from_file_location(
        "fixture", site.__file__.replace("site_lamp_turn.py", "office_lamp_fixture.py")
    )
    fixture = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(fixture)
    cfg = dict(
        actor="operator",
        thread="bound",
        grant="once",
        ledger=tmp_path / "turn.sqlite",
        expires_at=time.time() + 100,
        environment="fixture",
    )
    req = dict(actor="operator", thread="bound", message="one", text="打开办公室演示灯")
    restore = {**req, "message": "two", "text": site.RESTORE_REQUEST}
    with MockGateway() as gateway:
        lamp = fixture.LampFixture(gateway)
        before = lamp.read()

        def device(config, *args):
            result = lamp(config, *args)
            if args[0] == "restore" and lost_receipt:
                raise TimeoutError
            return result

        with pytest.raises(PermissionError):
            site.run_turn(cfg, restore, device)
        def score(*_):
            return {"model_action": "turn_on", "inference_ms": 1}
        assert site.run_turn(cfg, req, device, score)["status"] == "applied"
        with pytest.raises(PermissionError):
            site.run_turn(cfg, {**restore, "thread": "unbound"}, device)
        with pytest.raises(PermissionError):
            site.run_turn({**cfg, "expires_at": 0}, restore, device)
        receipt = site.run_turn(cfg, restore, device)
        assert receipt["status"] == ("pending_reconciliation" if lost_receipt else "restored")
        assert site.run_turn(cfg, {**restore, "message": "three"}, device) == receipt
        assert gateway.mock_commands_sent == 2
        assert lamp.read() == before
