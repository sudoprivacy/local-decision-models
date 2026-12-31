"""The optional compact review must keep the explicit inventory and independent vetoes."""

import json
import runpy
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from ldm.mentor import compact_pair, nine_wire, pair_coverage, pair_review, power_review

TEXT = "打开灯带1，射灯保持原样"
LABELS = "灯带1开筒灯无灯带2无射灯留"


def _evaluate(*, labels=LABELS, seen=None, extra=None, mentioned=None, mode="立即调整", raw=None, veto=None):
    def complete(prompt, source, schema, limit):
        if seen is not None:
            seen.append(prompt)
        assert json.loads(source)["原话"] == TEXT
        if prompt == power_review.SCOPE_REVIEW:
            return json.dumps({"地点": "待核实" if veto == "place" else "默认"})
        if prompt == pair_review.ORDER_PROMPT:
            return json.dumps({"时序判断": "明确时序词" if veto == "order" else "没有时序词"})
        if prompt == pair_coverage.PROMPT:
            return json.dumps({"类别": pair_coverage.POWER if veto == "effects" else pair_coverage.KEEP})
        if prompt == pair_coverage.SPEECH:
            return json.dumps({"类别": "示例" if veto == "speech" else "请求"})
        assert prompt == pair_review.PROMPT + pair_coverage.PAIR_CLARIFICATION + compact_pair._SUFFIX
        assert schema["required"] == ["涉及设备", "形式", "逐灯"] and limit == 148
        assert json.loads(source) == {"登记灯具": list(nine_wire.LAMPS), "原话": TEXT}
        if raw is not None:
            return raw
        return json.dumps(
            {"涉及设备": ["灯带1", "射灯"] if mentioned is None else mentioned, "形式": mode, "逐灯": labels}
            | (extra or {})
        )

    def score(schema, frame, text):
        assert (schema, frame, text) == ("request.purpose", {}, TEXT)
        return dict(
            model=nine_wire.MODEL,
            mode="advice",
            executed=False,
            inference_ms=12,
            purpose="read" if veto == "purpose" else "operate",
        )

    def roles(payload):
        assert payload["local_review"] and not any(n in payload["instruction"] for n in nine_wire.LAMPS)
        first, second = payload["targets"]
        return json.dumps(
            dict(
                request_id=payload["request_id"],
                steps=[dict(target=first, action="off" if veto == "alias" else "on", value=None)],
                preserve=[second],
            )
        )

    return compact_pair.evaluate_complete(TEXT, complete=complete, score=score, roles=roles)


def test_only_original_role_response_is_changed():
    seen = []
    assert _evaluate(seen=seen) == {
        "source": "independent_pair",
        "goals": {"灯带1": {"op": "on", "value": None}, "射灯": {"op": "preserve", "value": None}},
    }
    assert len(set(seen)) == len(seen) == 5


@pytest.mark.parametrize("veto", ["speech", "order", "effects", "place", "purpose", "alias"])
def test_vetoes_apply(veto):
    assert "goals" not in _evaluate(veto=veto)


@pytest.mark.parametrize(
    "change",
    [
        dict(mentioned=["射灯", "灯带1", "排风扇"]),
        dict(mentioned=["灯带1", "灯带1"]),
        dict(labels=LABELS.replace("筒灯无", "筒灯开")),
        dict(labels=LABELS.replace("射灯留", "射灯疑")),
        dict(labels=LABELS.replace("射灯留", "射灯调")),
        dict(mode="不能并行执行"),
        dict(labels=LABELS.replace("灯带1开", "灯带1关")),
    ],
)
def test_reject_conflicting_roles_or_scope(change):
    assert "goals" not in _evaluate(**change)


@pytest.mark.parametrize(
    "change",
    [
        dict(labels=LABELS[:-1]),
        dict(labels=["开", "无", "无", "留"]),
        dict(labels=LABELS + "\n"),
        dict(labels="开无无留"),
        dict(labels=LABELS.replace("射灯", "筒灯")),
        dict(labels=LABELS.replace("筒灯无灯带2无", "灯带2无筒灯无")),
        dict(labels=LABELS.replace("留", "保")),
        dict(extra={"灯带1": "打开"}),
        dict(labels=None),
        dict(raw='{"逐灯":null,"逐灯":null}'),
        dict(raw="[]"),
        dict(mode="立即"),
    ],
)
def test_invalid_answer_has_no_long_format_retry(change):
    seen = []
    with pytest.raises(ValueError):
        _evaluate(seen=seen, **change)
    assert len(set(seen)) == len(seen) == 5


def test_isolated_package(tmp_path):
    build = runpy.run_path(str(Path(__file__).parents[1] / "scripts/build_mentor_native.py"))["build"]
    worker = tmp_path / "compact.pyz"
    reference = tmp_path / "control.pyz"
    old = build(reference, keep_review=True)
    assert (
        old
        != build(worker, compact_keep_review=True)
        == build(tmp_path / "repeat.pyz", compact_keep_review=True)
    )
    with pytest.raises(ValueError, match="multiple_studies"):
        build(tmp_path / "bad.pyz", compact_keep_review=True, keep_review=True)
    with zipfile.ZipFile(reference) as before, zipfile.ZipFile(worker) as after:
        assert set(after.namelist()) - set(before.namelist()) == {"mentor/compact_pair.py"}
        assert set(before.namelist()) - set(after.namelist()) == set()
        assert [name for name in before.namelist() if before.read(name) != after.read(name)] == [
            "mentor/native_power.py"
        ]
        assert after.read("mentor/native_power.py") == before.read("mentor/native_power.py").replace(
            b"from .pair_review import evaluate_complete", b"from .compact_pair import evaluate_complete"
        )
    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(worker)], input=b"{}\n", capture_output=True, timeout=12, check=True
    )
    assert json.loads(proc.stdout) == {"error": "unavailable"} and not proc.stderr
