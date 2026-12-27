"""Test the optional comparison using synthetic inputs and local, non-sending doubles."""

import json
from importlib import util
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest

from ldm.mentor.comparison import compare_turn, render_comparison
from ldm.mentor.nine_wire import LAMPS, MODEL
from ldm.mentor.preview import preview
from ldm.mentor.privacy import Context

RAW = "把射灯亮度调到35%，同时关闭筒灯"


def ctx():
    return Context("fixture", "thread", "room", LAMPS, True, False)


def reply(data):
    a, b = data["targets"]
    v = data["values"][0]
    return json.dumps(
        dict(
            request_id=data["request_id"],
            steps=[dict(target=a, action="bright", value=v), dict(target=b, action="off", value=None)],
            preserve=[],
        )
    )


def nine():
    return dict(
        result=dict(action="turn_off", target=LAMPS["筒灯"]), elapsed_ms=1, model=MODEL, executed=False
    )


class Probe:
    calls = 0

    def paired(self, text, review):
        assert text == RAW
        self.calls += 1
        self.review = review
        return nine(), reply(review)


class Gate:
    receipt = {"model": "claude-opus-5-5", "provider_ms": 3, "elapsed_ms": 10, "completed": 1}

    def __init__(self, mode):
        self.mode = mode
        self.stages = []

    def supports(self, payload):
        self.stages.append("preflight")
        assert set(payload) == {"instruction", "request_id", "targets", "values"}
        assert all(
            k not in str(payload) for k in ("射灯", "筒灯", "room", "fixture", "thread", "local_review")
        )
        assert "35" not in payload["instruction"]
        self.payload = payload
        return self.mode != "unknown"

    def open(self):
        self.stages.append("open")
        return self

    def ready(self):
        self.stages.append("ready")
        return self.mode != "unready" and not (self.mode == "revoked" and "call" in self.stages)

    def __call__(self, data):
        assert data == self.payload
        self.stages.append("call")
        if self.mode == "failed":
            raise OSError("sensitive failure")
        answer = json.loads(reply(data))
        if self.mode == "stale":
            answer["request_id"] = "wrong"
        if self.mode == "wrong":
            answer["steps"][1]["action"] = "on"
        return json.dumps(answer)


@pytest.mark.parametrize(
    "mode,expected,sent",
    [
        ("ok", "verified", True),
        ("unknown", "outside_suite", False),
        ("unready", "failed", False),
        ("revoked", "failed", True),
        ("failed", "failed", True),
        ("wrong", "disagree", True),
        ("stale", "disagree", True),
    ],
)
def test_projected_proposals_require_independent_agreement_and_continuing_checks(mode, expected, sent):
    gate = Gate(mode)
    probe = Probe()
    out = compare_turn(RAW, probe=probe, context=ctx, adapter=gate, start_gate=gate.open)
    assert gate.stages.count("call") == int(sent)
    assert probe.calls == 1
    assert probe.review["request_id"] != gate.payload["request_id"]
    assert out["state"] == expected
    display = render_comparison(out)
    assert "sensitive failure" not in display and gate.payload["request_id"] not in display
    assert "未操作设备，未创建预约" in display
    assert (out["plan"] is not None) == (mode in ("ok", "unknown"))
    if mode == "ok":
        assert gate.stages == ["preflight", "open", "ready", "call", "ready"]
        assert "把射灯亮度调到 35%，关闭筒灯" in display


@pytest.mark.parametrize("raw", ["卧室筒灯和射灯", "打开灯带1", "查询筒灯"])
def test_single_and_private_turns_never_boot_external_worker(raw):
    def probe(kind, data):
        assert kind == "nine" and data == raw
        r = nine()
        r["result"] = (
            {"action": "clarify"}
            if raw.startswith("卧")
            else dict(
                action="turn_on" if "灯带" in raw else "read",
                target=LAMPS["灯带1"] if "灯带" in raw else LAMPS["筒灯"],
            )
        )
        return r

    gate = Gate("ok")
    out = compare_turn(raw, probe=probe, context=ctx, adapter=gate, start_gate=gate.open)
    assert not gate.stages and out["receipt"] is None


def test_missing_combined_review_does_not_retry_separately():
    class Bad:
        def paired(self, text, review):
            return nine(), None

        def __call__(self, *a):
            pytest.fail("replayed request")

    assert preview(RAW, probe=Bad())["结果"] == "local_review_failed"


@pytest.mark.parametrize(
    "action,code,why",
    [
        ("future_rule", "future_vs_now", "时间要求不一致"),
        ("help_request", "non_action", "意图不一致"),
        ("text_request", "non_action", "意图不一致"),
    ],
)
def test_model_disagreement_is_explained_without_sending(action, code, why):
    class Conflict:
        def paired(self, raw, review):
            first = nine()
            first["result"]["action"] = action
            return first, reply(review)

    gate = Gate("ok")
    result = compare_turn(RAW, probe=Conflict(), context=ctx, adapter=gate, start_gate=gate.open)
    assert result["reason"] == code
    assert result["plan"] is None and not gate.stages
    assert why in render_comparison(result)


def test_change_of_binding_before_external_submit_is_terminal():
    gate = Gate("ok")

    def current():
        if "ready" in gate.stages:
            return Context("other", "thread", "room", LAMPS, True, False)
        return ctx()

    with pytest.raises(ValueError, match="stale_context"):
        compare_turn(RAW, probe=Probe(), context=current, adapter=gate, start_gate=gate.open)
    assert "call" not in gate.stages


def test_projected_archive_is_a_distinct_plugin_without_device_or_scheduler_tools():
    path = Path(__file__).resolve().parents[1] / "scripts/build_mentor_preview.py"
    spec = util.spec_from_file_location("build", path)
    mod = util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    b = BytesIO()
    mod.build(b, projected=True)
    with ZipFile(b) as z:
        assert b"id: mentor-projected" in z.read("plugin.yaml")
        assert set(z.namelist()) == {"main.py", "plugin.yaml", "base.py"} | {
            f"mentor/{m}.py" for m in (*mod.MODULES, "comparison", "protected")
        }
        for name in z.namelist():
            if name.endswith(".py"):
                compile(z.read(name), name, "exec")


@pytest.mark.parametrize("reported", [False, True, 0, None])
def test_preflight_can_never_issue_an_external_request(monkeypatch, reported):
    from subprocess import CompletedProcess

    from ldm.mentor import protected

    def run(args, **kwargs):
        assert args == ["pinned", "--projected"]
        assert json.loads(kwargs["input"]) == {"instruction": "example"}
        return CompletedProcess(
            args, 0, json.dumps(dict(configured="claude-opus-5-5", examples=1, sent=reported)).encode(), b""
        )

    monkeypatch.setattr(protected, "_args", lambda manifest: ([], {"MENTOR_ADAPTER": "pinned"}))
    monkeypatch.setattr(protected.subprocess, "run", run)
    lab = protected.ProtectedLab("manifest")
    if reported is False:
        assert lab.supports({"instruction": "example"}) is True
    else:
        with pytest.raises(OSError):
            lab.supports({"instruction": "example"})


def test_joint_wire_preserves_order_and_cannot_replay_failed_review(monkeypatch, capsys):
    import sys
    from io import StringIO

    from ldm.mentor.session import worker

    source = worker()
    payload = {"kind": "pair", "input": {"text": "user words", "review": {"local_review": True}}}
    monkeypatch.setattr(sys, "stdin", StringIO(json.dumps(payload) + "\n"))
    pre, loop = source.split("for line in sys.stdin:")
    namespace = {}
    exec(pre, namespace)
    calls = []

    def run(raw):
        calls.append(("nine", raw))
        return nine()

    def suggest(review):
        calls.append(("review", review))
        raise ValueError("private diagnostic")

    namespace.update(run=run, suggest=suggest)
    exec("for line in sys.stdin:" + loop, namespace)
    assert calls == [("nine", "user words"), ("review", {"local_review": True})]
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2 and "private diagnostic" not in lines[1]
    assert json.loads(lines[1])["out"]["review"] is None
