import time
from concurrent.futures import ThreadPoolExecutor
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from zipfile import ZipFile

import pytest

from ldm.mentor.power_trial import PowerScope, ReviewedGoal, Snapshot
from ldm.mentor.trial_operator import Employee, invitation

SPEC = spec_from_file_location("trial_bridge", Path(__file__).parents[1] / "plugins/mentor-trial/bridge.py")
bridge = module_from_spec(SPEC)
SPEC.loader.exec_module(bridge)
OWNER = Employee("actor", "thread", "agent")
APPROVED = ReviewedGoal("打开筒灯，射灯不要动", "筒灯", frozenset({"射灯"}), True)


def ask(path, actor="actor", thread="thread", agent="agent", msg="m", text=APPROVED.utterance, timeout=3):
    return bridge.forward(path, actor, thread, agent, msg, text, timeout=timeout)


def claim(gate):
    for _ in range(100):
        trial = gate.claim(APPROVED)
        if trial:
            return trial
        time.sleep(0.01)
    pytest.fail("no employee turn")


def test_one_message_can_be_claimed_and_answered_once(tmp_path):
    path = tmp_path / "test.sqlite"
    assert ask(path) == bridge.CLOSED
    with invitation(path, bridge.TABLE, OWNER) as gate, ThreadPoolExecutor(max_workers=2) as pool:
        assert gate.claim(APPROVED) is None
        jobs = [pool.submit(ask, path, msg=m) for m in ("x", "y")]
        assert claim(gate)
        with pytest.raises(ValueError, match="already_claimed"):
            gate.claim(APPROVED)
        gate.finish("done")
        with pytest.raises(ValueError, match="invalid_ticket"):
            gate.finish("changed")
        assert sorted(job.result() for job in jobs) == sorted([bridge.CLOSED, "done"])
        assert ask(path) == bridge.CLOSED
    assert not path.exists()


def test_closed_invitation_will_not_produce_a_handoff(tmp_path):
    path = tmp_path / "test.sqlite"
    with invitation(path, bridge.TABLE, OWNER) as gate, ThreadPoolExecutor(1) as pool:
        job = pool.submit(ask, path)
        trial = claim(gate)
        gate.finish("closed")
        assert job.result() == "closed"
        with pytest.raises(ValueError, match="invalid_invitation"):
            trial.prepare(read=lambda: pytest.fail("should not read"), probe_for_frame=None)


def test_build_trial_frontend_is_separate_and_reproducible(tmp_path):
    builder = Path(__file__).parents[1] / "scripts/build_mentor_preview.py"
    spec = spec_from_file_location("trial_build", builder)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    first, second = tmp_path / "a.zip", tmp_path / "b.zip"
    with pytest.raises(ValueError, match="incompatible"):
        mod.build(first, projected=True, trial=True)
    mod.build(first, trial=True)
    mod.build(second, trial=True)
    assert first.read_bytes() == second.read_bytes()
    with ZipFile(first) as trial:
        assert set(trial.namelist()) == {"main.py", "plugin.yaml", "bridge.py"}
        assert b"mentor-trial" in trial.read("plugin.yaml")
        assert not any(
            b"subprocess" in trial.read(n) or b"http://" in trial.read(n) for n in trial.namelist()
        )


@pytest.mark.parametrize(
    "bad",
    [
        {"actor": "other"},
        {"thread": "other"},
        {"agent": "other"},
        {"agent": ""},
        {"msg": ""},
        {"text": " "},
        {"text": "x" * 301},
    ],
)
def test_unbound_turn_never_occupies_a_slot(tmp_path, bad):
    path = tmp_path / "test.sqlite"
    with invitation(path, bridge.TABLE, OWNER) as gate:
        assert ask(path, **bad) == bridge.CLOSED
        assert gate.claim(APPROVED) is None


def test_unreviewed_text_cannot_get_a_plan(tmp_path):
    path = tmp_path / "test.sqlite"
    with invitation(path, bridge.TABLE, OWNER) as gate, ThreadPoolExecutor(1) as pool:
        job = pool.submit(ask, path, text="请打开所有灯")
        with pytest.raises(ValueError, match="unreviewed_input"):
            claim(gate)
        assert "未提交" in job.result()
        assert ask(path) == bridge.CLOSED


def test_scoped_invitation_claims_raw_text_without_an_answer_key(tmp_path):
    from ldm.mentor.nine_wire import MODEL

    raw = "现在请把筒灯点亮吧"
    seen = []

    class Probe:
        def __call__(self, kind, text):
            seen.append((kind, text))
            return {
                "model": MODEL,
                "executed": False,
                "elapsed_ms": 5,
                "result": {"target": "色温灯2", "action": "turn_on"},
            }

        def review_power(self, text):
            seen.append(("verify", text))
            return {"power": True, "target": "筒灯"}

    scope = PowerScope(frozenset({("筒灯", True), ("灯带2", True)}))
    frames = iter(
        Snapshot("session", str(t), t, ((False, 90, 3000),) * 4, "digest", True) for t in (1.0, 2.0)
    )
    path = tmp_path / "test.sqlite"
    with invitation(path, bridge.TABLE, OWNER) as gate, ThreadPoolExecutor(1) as pool:
        job = pool.submit(ask, path, text=raw)
        for _ in range(100):
            trial = gate.claim(scope)
            if trial:
                break
            time.sleep(0.01)
        assert trial is not None
        offer = trial.prepare(read=lambda: next(frames), probe_for_frame=lambda _: Probe(), clock=lambda: 2.1)
        assert seen == [("nine", raw), ("verify", raw)]
        assert offer.command == "打开筒灯" and offer.independently_reviewed
        gate.finish("dry")
        assert job.result() == "dry"
        assert ask(path, msg="another") == bridge.CLOSED


def test_invitation_is_not_recreated_or_extended_on_timeout(tmp_path):
    path = tmp_path / "test.sqlite"
    with invitation(path, bridge.TABLE, OWNER):
        with pytest.raises(FileExistsError), invitation(path, bridge.TABLE, OWNER):
            pass
        assert ask(path, timeout=0) == bridge.UNKNOWN
        assert ask(path) == bridge.CLOSED
    with pytest.raises(ValueError), invitation(path, bridge.TABLE, OWNER, ttl=150):
        pass
    assert not path.exists()
