import importlib.util
import time
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "site_lamp", Path(__file__).resolve().parents[1] / "scripts/site_lamp_turn.py"
)
site = importlib.util.module_from_spec(spec)
spec.loader.exec_module(site)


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
