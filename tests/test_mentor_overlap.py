"""Only alias review of an eligible synthetic request can run beside the primary."""

import json
import subprocess
import sys
from pathlib import Path
from threading import Barrier
from zipfile import ZipFile

import pytest

from ldm.mentor import nine_wire, office_preview

TEXT = "开灯带1，射灯保持不动"


class Probe:
    def __init__(self, error=None):
        self.calls = []
        self.barrier = Barrier(2, timeout=3)
        self.error = error

    def __call__(self, kind, data):
        self.calls.append(kind)
        if kind in ("teacher", "nine"):
            self.barrier.wait()
        if self.error == kind:
            raise TimeoutError("sensitive")
        if kind == "nine":
            assert data == TEXT
            return {
                "model": nine_wire.MODEL,
                "executed": False,
                "elapsed_ms": 10,
                "result": {"action": "clarify", "target": "色温灯1"},
                "named_review": {"灯带1": "turn_on", "射灯": "keep"},
            }
        if kind == "teacher":
            assert data["local_review"] is True
            assert all(n not in json.dumps(data, ensure_ascii=False) for n in nine_wire.LAMPS)
            target, keep = data["targets"]
            return json.dumps(
                {
                    "request_id": "old" if self.error == "stale" else data["request_id"],
                    "steps": [{"target": target, "action": "on", "value": None}],
                    "preserve": [keep],
                }
            )
        if kind == "power_check":
            assert data == TEXT
            return {"target": "灯带1", "power": True}
        assert kind == "preview_check" and data[0] == TEXT
        return "verified"


def test_both_start_before_either_finishes_and_review_still_runs():
    probe = Probe()
    result = office_preview._verified(TEXT, probe, overlap=True)
    assert result["计划"] == {"步骤": [{"设备": "灯带1", "动作": "on", "值": None}], "保持原状": ["射灯"]}
    assert sorted(probe.calls[:2]) == ["nine", "teacher"]
    assert probe.calls[2:] == ["power_check", "preview_check"]
    assert result["实物写入"] is result["云端调用"] is False


@pytest.mark.parametrize("error", ["teacher", "nine", "stale"])
def test_failed_branch_cannot_authorize_a_plan_or_retry(error):
    probe = Probe(error)
    result = office_preview._verified(TEXT, probe, overlap=True)
    assert result["计划"] is None
    assert "sensitive" not in json.dumps(result)
    assert sorted(probe.calls) == ["nine", "teacher"]
    if error != "stale":
        assert result["结果"] == ("local_failed" if error == "nine" else "local_review_failed")


@pytest.mark.parametrize("raw", ["我回家后开灯带1，射灯别动", "帮我看一下射灯"])
def test_private_and_single_target_keep_existing_route(raw):
    seen = []

    def probe(kind, data):
        seen.append(kind)
        if kind == "preview_check":
            assert data[0] == raw and data[1]["步骤"][0]["动作"] == "read"
            return "verified"
        assert kind == "nine" and data == raw
        return {
            "model": nine_wire.MODEL,
            "executed": False,
            "elapsed_ms": 2,
            "result": {"action": "read", "target": "色温灯4"},
        }

    result = office_preview._verified(raw, probe, overlap=True)
    if raw == "帮我看一下射灯":
        assert seen == ["nine", "preview_check"]
        assert result["计划"]["步骤"][0]["动作"] == "read"
    else:
        assert seen == ["nine"]
        assert not result["计划"] and result["结果"] == "local_only"


def test_only_synthetic_entry_enables_overlap_and_no_diagnostic_ballots_ship(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "build_mentor_native.py"
    for mode in ("context", "overlap"):
        subprocess.run(
            [sys.executable, "-B", str(script), f"--office-{mode}-preview", str(tmp_path / mode)],
            check=True,
            capture_output=True,
        )
    with ZipFile(tmp_path / "context") as old, ZipFile(tmp_path / "overlap") as new:
        assert old.namelist() == new.namelist()
        assert not any(s.endswith(("joint_cycle.py", "joint_replay.py")) for s in new.namelist())
        hook = "mentor/office_preview.py"
        assert [s for s in old.namelist() if old.read(s) != new.read(s)] == [hook]
        assert old.read(hook).replace(
            b"else _verified(text, probe)", b"else _verified(text, probe, overlap=True)"
        ) == new.read(hook)
        assert b"web.render(check(text, result))" in new.read(hook)
        assert b"native_power.serve(io.BytesIO(raw), sink)" in new.read(hook)
