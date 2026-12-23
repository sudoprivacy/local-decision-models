"""The warm CLI still authenticates each turn and never resubmits a lost write."""

import hashlib
import json
import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from site_field_process import NativeFieldProcess

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def native_worker(tmp_path):
    # Exercise real process pipes, the deployed request loop and native CLI-shaped
    # stdin/stdout. Only the site monitor and the native lamp are synthetic.
    archive = tmp_path / "field.zip"
    archive.write_bytes(b"reviewed fixture")
    grant = tmp_path / "grant.json"
    grant.write_text(json.dumps({"target": {"gateway_identity": "bound"}, "interface": "read-only-iface"}))
    cli = tmp_path / "field_cli.py"
    cli.write_text(textwrap.dedent("""
        import importlib.util, json, os, sys, types
        from pathlib import Path
        from types import SimpleNamespace
        spec = importlib.util.spec_from_file_location("wrapper", WRAPPER)
        wrapper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(wrapper)
        pkg = types.ModuleType("ldm")
        pkg.__path__ = []
        sys.modules["ldm"] = pkg
        root = Path(sys.argv[-1]).parent
        class Monitor:
            def __init__(self, config, *, track_interfaces):
                assert track_interfaces is True
                assert config["interface"] is None
                self.n = 0
            def __enter__(self): return self
            def __exit__(self, *_): pass
            def reader(self):
                self.n += 1
                return self.n
        sys.modules["site_lamp_status"] = SimpleNamespace(RegisteredGatewayMonitor=Monitor,
            approval_active=lambda cfg: not (root/"revoked").exists())
        field = SimpleNamespace(_reader=lambda policy: "original")
        def main(args):
            if sys.stdin.readline().strip() != "fixture-secret":
                print('{"error_code":"lamp_denied"}')
                return 1
            if args == ["lost"]:
                with (root/"writes").open("a") as f: f.write("1")
                os._exit(13)
            print(json.dumps({"reader": field._reader(SimpleNamespace(gateway_identity=args[-1])),
                              "pid": os.getpid()}))
            return 0
        field.main = main
        sys.exit(wrapper.serve(field, Path(sys.argv[1]), sys.argv[2], Path(sys.argv[-1])))
    """).replace("WRAPPER", repr(str(ROOT / "packaging/office-windows/field_cli.py"))))
    prefix = [sys.executable, "-B", str(cli), str(archive), hashlib.sha256(archive.read_bytes()).hexdigest()]
    with NativeFieldProcess(prefix, grant) as worker:
        def request(arg, token=b"fixture-secret"):
            return worker.run_command([*prefix, arg], input=token + b"\n", capture_output=True, timeout=8)
        yield request


def test_rechecks_identity_token_and_approval_per_command(native_worker, tmp_path):
    a = json.loads(native_worker("bound").stdout)
    assert a["reader"] == 1
    assert native_worker("bound", b"wrong").returncode == 1
    b = json.loads(native_worker("bound").stdout)
    assert b == {"pid": a["pid"], "reader": 2}
    assert json.loads(native_worker("outside").stdout)["reader"] == "original"
    (tmp_path / "revoked").touch()
    assert native_worker("bound").returncode == 1


def test_lost_native_reply_is_never_replayed(native_worker, tmp_path):
    with pytest.raises(ValueError, match="Missing native"):
        native_worker("lost")
    assert (tmp_path / "writes").read_text() == "1"
    assert native_worker("bound").returncode == 0
    assert (tmp_path / "writes").read_text() == "1"


def test_changed_archive_is_not_used(native_worker, tmp_path):
    assert native_worker("bound").returncode == 0
    (tmp_path / "field.zip").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Missing native"):
        native_worker("bound")


@pytest.fixture
def probe_worker(tmp_path, monkeypatch, request):
    """Exercise the actual private pipe and request loop with no network."""
    import site_field_process as transport

    setting = getattr(request, "param", None)
    if setting is None:
        monkeypatch.delenv("LDM_LAMP_PRECONNECT_FINAL", raising=False)
        monkeypatch.delenv("LDM_LAMP_SINGLE_STREAM_CHECK", raising=False)
        monkeypatch.delenv("LDM_LAMP_OVERLAP_FINAL_PROBE", raising=False)
    else:
        monkeypatch.setenv("LDM_LAMP_PRECONNECT_FINAL", setting)
        monkeypatch.setenv("LDM_LAMP_SINGLE_STREAM_CHECK", setting)
        monkeypatch.setenv("LDM_LAMP_OVERLAP_FINAL_PROBE", setting)
    archive = tmp_path / "fixture.zip"
    archive.write_bytes(b"fixture")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    monkeypatch.setattr(transport, "NAMED_LAMP_RELEASE", digest)
    grant = tmp_path / "grant.json"
    grant.write_text(json.dumps({"target": {"gateway_identity": "local"}, "actor": "a", "thread": "b",
                                 "grant": "c", "grant_mode": "repeatable"}))
    cli = tmp_path / "field_cli.py"
    cli.write_text(textwrap.dedent("""
        import json, sys, types
        from pathlib import Path
        from types import SimpleNamespace
        sys.path.insert(0, FIELD)
        import field_cli
        root = Path(sys.argv[-1]).parent
        def active(_):
            return not (root / "revoked").exists()
        class Monitor:
            def __init__(self, *a, **kw): pass
            def __enter__(self): return self
            def __exit__(self, *a): pass
            def reader(self): return "fresh"
            def prepare_power_reader(self):
                (root / "started").touch()
                if (root / "gate").exists():
                    import time
                    for _ in range(250):
                        if (root / "first-read").exists():
                            break
                        time.sleep(.01)
                    else:
                        raise ValueError("The pipe waited before handing off the initial read")
                if (root / "fail").exists(): raise ValueError("mismatch")
                return (None, None, object())
            def consume_power_reader(self, prepared):
                return prepared[2]
        def run(field, args, **kw):
            assert sys.stdin.readline().strip() == "fixture-secret"
            if isinstance(kw.get("final_monitor"), Monitor):
                (root / "probe-enabled").touch()
            if kw.get("reserve_stream") is object:
                (root / "preconnect").touch()
            if kw.get("final_check") is object:
                (root / "single-stream").touch()
            if kw.get("check_name") is not None:
                (root / "check-name").touch()
            policy = SimpleNamespace(gateway_identity=args[-1])
            initial = field._reader(policy)
            pair = kw.get("final_seed")
            if pair is not None and pair[0] is initial:
                (root / "first-read").touch()
                assert pair[1].result()[2] is not initial
                print(json.dumps(["probe", "independent"]))
            else:
                print(json.dumps([initial if isinstance(initial, str) else "probe", field._reader(policy)]))
            return 0
        field_cli.run = run
        field = SimpleNamespace(_reader=lambda _: "outside", DomainError=RuntimeError)
        sys.modules["ldm"] = SimpleNamespace(__path__=[])
        sys.modules["ldm.yeelight_room"] = SimpleNamespace(LampReadback=object, final_lamp_state=object, reserve_lamp_stream=object)
        sys.modules["site_lamp_status"] = SimpleNamespace(RegisteredGatewayMonitor=Monitor, approval_active=active)
        sys.modules["site_field_process"] = SimpleNamespace(NAMED_LAMP_RELEASE=sys.argv[2])
        sys.exit(field_cli.serve(field, Path(sys.argv[1]), sys.argv[2], Path(sys.argv[-1])))
    """).replace("FIELD", repr(str(ROOT / "packaging/office-windows"))))
    prefix = [sys.executable, "-B", str(cli), str(archive), digest]
    with NativeFieldProcess(prefix, grant) as worker:
        def run(marker, command="set-power", identity="local"):
            args = [*prefix, command, "off", "on", "test-message", identity]
            result = worker.run_command(args, input=b"fixture-secret\n", capture_output=True,
                                        timeout=8, gateway_probe=marker)
            return json.loads(result.stdout)
        yield worker, run


@pytest.mark.parametrize("probe_worker,enabled", [(None, False), ("0", False), ("yes", False), ("1", True)],
                         indirect=["probe_worker"])
def test_final_check_opt_in_is_owned_by_the_worker(probe_worker, tmp_path, enabled):
    _, run = probe_worker
    assert run(None) == ["fresh", "fresh"]
    assert (tmp_path / "single-stream").exists() is enabled
    assert not (tmp_path / "preconnect").exists()  # Legacy environment must never open a third connection.
    assert (tmp_path / "probe-enabled").exists() is enabled


def test_transport_setting_tracks_the_enrollment_and_can_be_removed_live(probe_worker, tmp_path):
    _, run = probe_worker
    grant = json.loads((tmp_path / "grant.json").read_bytes())
    scope = hashlib.sha256(json.dumps(grant, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    option, seen = tmp_path / "lamp-transport.txt", tmp_path / "single-stream"
    for value in (b"1", b"ordered-v1 " + b"0" * 64, ("ordered-v1 " + scope + "x").encode(),
                  ("preconnect-v1 " + scope).encode()):
        option.write_bytes(value)
        run(None)
        assert not seen.exists()
        assert not (tmp_path / "preconnect").exists()
    option.write_bytes(("ordered-v1 " + scope).encode())
    run(None, command="other")
    assert not seen.exists()
    run(None)
    assert seen.exists()
    assert (tmp_path / "probe-enabled").exists()
    assert not (tmp_path / "preconnect").exists()
    (tmp_path / "probe-enabled").unlink()
    option.unlink()
    seen.unlink()
    run(None)
    assert not seen.exists()
    assert not (tmp_path / "probe-enabled").exists()


def test_power_probe_overlaps_name_read_and_does_not_supply_final_check(probe_worker, tmp_path):
    worker, run = probe_worker

    def names(target):
        import time
        for _ in range(200):
            if (tmp_path / "started").exists():
                return target
            time.sleep(.01)
        pytest.fail("Expected overlapping gateway verification")

    elapsed = {}
    row, tag = worker.probe_while_reading(names, "bound", elapsed=elapsed)
    assert row == "bound" and tag
    assert elapsed.keys() == {"names", "probe", "both"}
    assert all(type(x) is int and 0 <= x <= elapsed["both"] for x in elapsed.values())
    assert run(tag) == ["probe", "fresh"]
    assert run(tag) == ["fresh", "fresh"]


def test_probe_is_scoped_to_next_matching_power_frame(probe_worker):
    worker, run = probe_worker

    def probe():
        return worker.probe_while_reading(str, 1)[1]

    first, second = probe(), probe()
    assert first != second
    assert run(first) == ["fresh", "fresh"]
    assert run(second) == ["fresh", "fresh"]
    assert run(probe(), command="prepare") == ["fresh", "fresh"]
    assert run(probe(), identity="other") == ["outside", "outside"]
    with worker.lock:
        assert worker.probe_while_reading(str, 42) == ("42", None)


def test_failed_name_resolution_drains_the_probe(probe_worker):
    worker, run = probe_worker
    with pytest.raises(KeyError):
        worker.probe_while_reading({}.__getitem__, "gone")
    assert run(None) == ["fresh", "fresh"]


@pytest.mark.parametrize("failure", ["revoked", "fail", "changed"])
def test_invalid_grant_or_gateway_probe_stops_before_command(probe_worker, tmp_path, failure):
    worker, run = probe_worker
    # Prove that the worker has read the original grant before we replace it.
    assert run(None) == ["fresh", "fresh"]
    if failure == "changed":
        (tmp_path / "grant.json").write_text("{}")
    else:
        (tmp_path / failure).touch()
    with pytest.raises(ValueError, match="Unverified"):
        worker.probe_while_reading(str, 1)
    assert worker.process is None


@pytest.mark.parametrize("case", ["match", "wrong", "expired_option", "no_ordered", "third", "wrong_receiver"])
def test_second_identity_is_independent_bound_and_disposable(probe_worker, tmp_path, case):
    worker, run = probe_worker
    cfg = json.loads((tmp_path / "grant.json").read_bytes())
    scope = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    option = tmp_path / "lamp-identity.txt"
    option.write_text("udp-names-v1 " + scope)
    if case != "no_ordered":
        (tmp_path / "lamp-transport.txt").write_text("ordered-v1 " + scope)
    first = worker.probe_while_reading(str, 1)[1]
    if case == "match":
        (tmp_path / "gate").touch()
    _, second = worker.probe_while_reading(str, 2, previous="different" if case == "wrong" else first)
    assert first and second and first != second
    if case == "expired_option":
        option.write_text("udp-v1 " + scope)
    if case == "third":
        second = worker.probe_while_reading(str, 3, previous=second)[1]
    if case == "wrong_receiver":
        assert run(first) == ["fresh", "fresh"]
    else:
        assert run(second) == ["probe", "independent" if case == "match" else "fresh"]
    assert run(second) == ["fresh", "fresh"]


def test_failed_unpaired_identity_closes_pipe_before_dispatch(probe_worker, tmp_path):
    worker, _ = probe_worker
    marker = worker.probe_while_reading(str, 1)[1]
    (tmp_path / "fail").touch()
    with pytest.raises(ValueError, match="Unverified"):
        worker.probe_while_reading(str, 2, previous=marker)
    assert worker.process is None


@pytest.mark.parametrize("case", ["verified", "flag_removed", "old_marker", "busy", "wrong_target"])
def test_joint_selection_never_falls_back_to_unchecked_cli(probe_worker, tmp_path, case):
    worker, _ = probe_worker
    cfg = json.loads((tmp_path / "grant.json").read_bytes())
    scope = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    setting = tmp_path / "lamp-identity.txt"
    setting.write_text("udp-joint-v1 " + scope)
    (tmp_path / "lamp-transport.txt").write_text("ordered-v1 " + scope)
    marker = worker.probe_while_reading(str, 1)[1]
    assert marker
    if case == "flag_removed":
        setting.unlink()
    if case == "old_marker":
        marker = "old"
    command = [*worker.cli, "set-power", "off", "on", "test-message", "local"]

    def run():
        return worker.run_command(command, input=b"fixture-secret\n", capture_output=True, timeout=8,
                                  gateway_probe=marker, checked_lamp={"host": "fixture", "advice": {}})

    if case == "busy":
        with worker.lock, pytest.raises(ValueError, match="private worker"):
            run()
    elif case == "wrong_target":
        command[0] += "-other"
        with pytest.raises(ValueError, match="private worker"):
            run()
    elif case == "verified":
        assert json.loads(run().stdout) == ["probe", "independent"]
        assert (tmp_path / "check-name").exists()
        assert run().returncode == 1
        return
    else:
        assert run().returncode == 1
    assert not (tmp_path / "check-name").exists()


@pytest.mark.parametrize("case", ["hint", "timeout", "name_read", "write"])
def test_checked_group_meeting_identity_probe(monkeypatch, case):
    """Private pipe, real locks, no device. The group cannot borrow a hint or queue behind a write."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    import site_field_process as transport

    worker = NativeFieldProcess(["fixture", transport.NAMED_LAMP_RELEASE], "config")
    worker.process = SimpleNamespace(poll=lambda: None)
    frames = []
    entered, release, contended = (threading.Event() for _ in range(3))
    original = worker.lock

    def acquire(*args, **kwargs):
        ok = original.acquire(*args, **kwargs)
        if not ok:
            contended.set()
        return ok

    def exchange(process, frame, marker=None):
        data = json.loads(frame)
        frames.append(data)
        if "prepare_gateway" in data:
            entered.set()
            assert release.wait(3)
            return 0, data["prepare_gateway"].encode(), b""
        return 0, b"verified", b""

    def submit():
        return worker.run_command([*worker.cli, "set-group-power", "group", "expiry"],
                                  input=b"test\n", capture_output=True, timeout=.01 if case == "timeout" else 2,
                                  checked_group={"fixture": True})

    monkeypatch.setattr(worker, "lock", SimpleNamespace(acquire=acquire, release=original.release))
    monkeypatch.setattr(worker, "exchange", exchange)
    monkeypatch.setattr(transport.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected fallback"))
    with worker.io, ThreadPoolExecutor(max_workers=2) as pool:
        if case == "write":
            with original, pytest.raises(ValueError, match="private worker"):
                submit()
            assert not frames
            return
        probe = pool.submit(worker.probe_while_reading, str, 1, require_marker=case != "name_read")
        try:
            assert entered.wait(2)
            command = pool.submit(submit)
            assert contended.wait(2)
            if case == "hint":
                release.set()
                assert command.result(timeout=2).stdout == b"verified"
            else:
                with pytest.raises(ValueError, match="private worker"):
                    command.result(timeout=1)
        finally:
            release.set()
        assert probe.result(timeout=2)[0] == "1"
        assert not original.locked()
        assert len(frames) == (2 if case == "hint" else 1)
        if case == "hint":
            assert frames[1]["checked_group"] == {"fixture": True}
            assert "gateway_probe" not in frames[1] and "args" not in frames[1]


@pytest.mark.parametrize("case", ["ok", "write_failed", "too_early", "mismatch", "duplicate", "at_limit", "oversize"])
def test_group_partial_pipe_limits(monkeypatch, case):
    from io import BytesIO
    from types import SimpleNamespace

    import site_field_process as transport

    marker = "a" * 32
    monkeypatch.setattr(transport.secrets, "token_hex", lambda _: marker)
    process = SimpleNamespace(stdin=BytesIO(), stdout=BytesIO(), poll=lambda: None)
    worker = NativeFieldProcess(["fixture", transport.NAMED_LAMP_RELEASE], "config")
    monkeypatch.setattr(worker, "start", lambda: setattr(worker, "process", process))
    closed = []
    monkeypatch.setattr(worker, "close_process", lambda *, abort: closed.append(abort))
    args = ["set-group-power", "group", "expiry"]
    template = dict(token="test", group_digest=hashlib.sha256(json.dumps(args).encode()).hexdigest(),
                    checked_group={"fixture": ""}, observe_power=marker)
    n = 8192 - len(json.dumps(template).encode()) - 1
    body = {"fixture": "X" * (n + int(case == "oversize") if case in ("at_limit", "oversize") else 5)}
    replies = [{"power_ack": marker}]
    if case != "at_limit":
        replies.append({"group_partial": "obsolete" if case == "mismatch" else marker})
    if case == "duplicate":
        replies.append(replies[-1])
    if case == "too_early":
        replies.reverse()
    replies.append([0, "finished", ""])
    process.stdout = BytesIO(b"".join(json.dumps(v).encode() + b"\n" for v in replies))
    seen = []

    def partial():
        seen.append("partial")
        if case == "write_failed":
            raise BrokenPipeError

    def run():
        return worker.run_command([*worker.cli, *args], input=b"test\n", capture_output=True, timeout=3,
                                  on_power_ack=lambda: seen.append("ack"), checked_group=body,
                                  on_group_partial=partial)

    with worker:
        if case in ("too_early", "mismatch", "duplicate", "oversize"):
            with pytest.raises(ValueError):
                run()
            assert closed == ([] if case == "oversize" else [True])
        else:
            assert run().stdout == b"finished"
            assert seen == (["ack"] if case == "at_limit" else ["ack", "partial"])
            assert process.stdout.read() == b""
        sent = process.stdin.getvalue()
        assert sent.count(b"\n") == (0 if case == "oversize" else 1)
        if case == "at_limit":
            assert len(sent) == 8192 and "observe_partial" not in json.loads(sent)
        if case in ("too_early", "mismatch"):
            assert "partial" not in seen


@pytest.mark.parametrize("case", ["ok", "absent", "duplicate", "too_early", "wrong", "broken", "limit", "no_baseline"])
def test_power_sample_private_pipe(monkeypatch, case):
    from io import BytesIO
    from types import SimpleNamespace

    import site_field_process as transport

    marker = "b" * 32
    monkeypatch.setattr(transport.secrets, "token_hex", lambda _: marker)
    replies = [{"power_ack": marker}]
    if case not in ("absent", "limit"):
        replies.append({"power_sample": "old" if case == "wrong" else marker})
    if case == "duplicate":
        replies.append(replies[-1])
    if case == "too_early":
        replies.reverse()
    replies.append([0, "finished", ""])
    stream = BytesIO(b"".join(json.dumps(v).encode() + b"\n" for v in replies))
    process = SimpleNamespace(stdin=BytesIO(), stdout=stream, poll=lambda: None)
    worker = NativeFieldProcess(["fixture", transport.NAMED_LAMP_RELEASE], "config")
    monkeypatch.setattr(worker, "start", lambda: setattr(worker, "process", process))
    closed, seen = [], []
    monkeypatch.setattr(worker, "close_process", lambda *, abort: closed.append(abort))
    args = ["set-power", "off", "on", "test-message", "local"]
    checked = {} if case == "no_baseline" else {"baseline": ""}
    if case == "limit":
        frame = dict(token="test", gateway_probe="probe", checked_args=args, checked_lamp=checked, observe_power=marker)
        checked["baseline"] = "x" * (8191 - len(json.dumps(frame).encode()))

    def sample():
        seen.append("sample")
        if case == "broken":
            raise BrokenPipeError

    def run():
        return worker.run_command([*worker.cli, *args], input=b"test\n", capture_output=True, timeout=3,
                                  gateway_probe="probe", checked_lamp=checked, on_power_ack=lambda: seen.append("ack"),
                                  on_power_sample=sample)

    with worker:
        if case in ("duplicate", "too_early", "wrong", "no_baseline"):
            with pytest.raises(ValueError):
                run()
            assert closed == ([] if case == "no_baseline" else [True])
            assert seen.count("sample") == int(case == "duplicate")
        else:
            assert run().stdout == b"finished"
            assert seen == (["ack"] if case in ("absent", "limit") else ["ack", "sample"])
        sent = process.stdin.getvalue()
        assert sent.count(b"\n") == int(case != "no_baseline")
        if case == "limit":
            assert len(sent) == 8192 and "observe_sample" not in json.loads(sent)
