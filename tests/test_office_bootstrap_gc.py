import gc
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packaging" / "office-windows"))
import office_bootstrap_gc as boot


def runtime(monkeypatch):
    calls = []
    monkeypatch.setenv("MOSSWORK_OFFICE_BOOTSTRAP_GC", "1")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "argv", ["mosswork", "run"])
    monkeypatch.setattr(sys, "version_info", (3, 12, 10))
    monkeypatch.setattr(gc, "isenabled", lambda: True)
    monkeypatch.setattr(gc, "get_freeze_count", lambda: 300 + 500 * calls.count("freeze"))
    monkeypatch.setattr(gc, "collect", calls.append)
    monkeypatch.setattr(gc, "freeze", lambda: calls.append("freeze"))
    return calls


def test_rejects_unknown_files():
    with pytest.raises(ValueError, match="unverified"):
        boot.build_office_launch(b"# test")


@pytest.mark.parametrize("other", [
    dict(role="worker"), dict(role="web"), dict(workers=2), dict(reload=True),
    dict(canonical_configuration=object()), dict(version_info=(3, 12, 11)),
    dict(platform="linux"), dict(argv=["app", "init"]), dict(enabled=False), dict(opt_in=False),
])
def test_unused_modes_leave_runtime_unchanged(monkeypatch, other):
    calls = runtime(monkeypatch)
    args = dict(role="monolith", workers=1, reload=False, canonical_configuration=None)
    for key, value in other.items():
        if key in args:
            args[key] = value
        elif key == "enabled":
            monkeypatch.setattr(gc, "isenabled", lambda: False)
        elif key == "opt_in":
            monkeypatch.delenv("MOSSWORK_OFFICE_BOOTSTRAP_GC")
        else:
            monkeypatch.setattr(sys, key, value)
    assert boot._office_bootstrap_gc(**args) is None
    assert not calls


@pytest.mark.parametrize("enabled", [True, False])
def test_normal_import_sequence_before_service_and_no_freeze_on_reentry(monkeypatch, enabled):
    raw = (
        "def launch(role='monolith', workers=1, reload=False, canonical_configuration=None):\n"
        "    calls.append('import')\n" + boot.BOOTSTRAP + "    calls.append('server')\n"
    ).replace("\n", "\r\n").encode()
    monkeypatch.setattr(boot, "LAUNCH_SHA256", hashlib.sha256(raw).hexdigest())
    output = boot.build_office_launch(raw)
    assert output.count(b"\n") == output.count(b"\r\n")
    assert output.startswith(raw[:raw.index(b"    calls.append('server')")])
    calls = runtime(monkeypatch)
    if not enabled:
        monkeypatch.delenv("MOSSWORK_OFFICE_BOOTSTRAP_GC")
    monkeypatch.setitem(sys.modules, "octop.infra.setup.tls.store", SimpleNamespace(resolve_tls_paths=None))
    ns = dict(calls=calls, logger=SimpleNamespace(info=lambda msg, count, ms: calls.append(count)))
    exec(output, ns)
    assert not calls
    ns["launch"]()
    monkeypatch.setenv("MOSSWORK_OFFICE_BOOTSTRAP_GC", "1")
    ns["launch"]()
    assert calls == ["import", *([2, "freeze", 500] if enabled else []), "server", "import", "server"]


def test_office_launcher_requires_original_source():
    with pytest.raises(ValueError, match="revision"):
        boot.build_gc_launcher(b"pass")


def test_non_server_mode_keeps_original_entry(monkeypatch, tmp_path):
    import runpy

    calls = []
    monkeypatch.setattr(sys, "argv", ["mosswork", "version"])
    monkeypatch.setattr(runpy, "run_path", lambda path, run_name: calls.append((path, run_name)))
    boot.serve_with_office_gc(tmp_path / "launch.py", tmp_path, None)
    assert calls == [(str(tmp_path / "launch.py"), "__main__")]


@pytest.mark.parametrize("bad", ["bootstrap", "extra", "overlay", "bytecode", "already_loaded", "none"])
def test_bootstrap_requires_verified_overlay_and_reports_only_the_active_file(monkeypatch, tmp_path, bad):
    import runpy
    import threading

    runtime(monkeypatch)
    monkeypatch.delenv("MOSSWORK_OFFICE_BOOTSTRAP_GC")
    package = SimpleNamespace(__path__=[])
    monkeypatch.setitem(sys.modules, "octop", package)
    monkeypatch.delitem(sys.modules, "octop.launch", raising=False)
    monkeypatch.setattr(sys, "dont_write_bytecode", bad != "bytecode")
    if bad == "already_loaded":
        monkeypatch.setitem(sys.modules, "octop.launch", package)
    calls = []
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    portable = tmp_path / "launch.py"
    portable.write_bytes(b"portable")
    target = overlay / "launch.py"
    target.write_bytes(b"overlay")
    if bad == "extra":
        (overlay / "extra.py").touch()
    digests = {
        b"portable": "2c82c67e786ab7db48079742f7abe87900130ccdf638374bf37512c19ceeb99c",
        b"overlay": "cfe1044959106894fea24ccc5e1cf1f8c58fc57bab838bf432cfeac9252b2835",
    }
    if bad in ("bootstrap", "overlay"):
        digests[b"portable" if bad == "bootstrap" else b"overlay"] = "not verified"
    monkeypatch.setattr(hashlib, "sha256", lambda s: SimpleNamespace(hexdigest=lambda: digests[s]))
    monkeypatch.setattr(runpy, "run_path", lambda *a, **kw: {"_bootstrap": lambda: calls.append("bootstrap")})
    monkeypatch.setattr(runpy, "run_module", lambda name, **kw: calls.append((name, kw)))
    counts = iter([400, 1000])
    monkeypatch.setattr(gc, "get_freeze_count", lambda: next(counts))

    def start():
        monkeypatch.setitem(sys.modules, "octop.launch", SimpleNamespace(__file__=str(target)))
        observe()

    def thread(*, target, name, daemon):
        nonlocal observe
        observe = target
        assert daemon
        return SimpleNamespace(start=start)

    observe = None
    monkeypatch.setattr(threading, "Thread", thread)

    def invoke():
        boot.serve_with_office_gc(portable, overlay, lambda k, **data: calls.append((k, data)))

    if bad != "none":
        with pytest.raises((ValueError, RuntimeError)):
            invoke()
        assert calls == []
        assert not package.__path__
        return
    invoke()
    assert package.__path__ == [str(overlay)]
    assert calls == ["bootstrap", ("office-gc", {"active": True, "moved": 600}),
                     ("octop", {"run_name": "__main__", "alter_sys": True})]


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("available", [True, False])
def test_platform_cache_runs_only_on_server_path(monkeypatch, newline, available):
    import platform

    script = (
        "def entry(server, record):\n"
        "    if server:\n"
        "        def serve():\n"
        "            if server:\n"
        "                calls.append('verified')\n"
        "                baseline = gc.get_freeze_count()\n"
        "                calls.append('start')\n"
        "        serve()\n"
    ).replace("\n", newline).encode()
    monkeypatch.setattr(boot, "GC_LAUNCHER_SHA256", hashlib.sha256(script).hexdigest())
    output = boot.build_platform_launcher(script)
    assert output.count(newline.encode()) == output.count(b"\n")
    assert output.count(b"\r") == (output.count(b"\n") if newline == "\r\n" else 0)
    calls = []

    def query():
        calls.append("query")
        if not available:
            raise OSError("private error")
        return "private platform value"

    def record(stage, **fields):
        assert stage == "office-platform"
        assert set(fields) == {"active", "elapsed_ms"}
        assert fields["elapsed_ms"] >= 0 and fields["active"] is available
        calls.append("record")

    monkeypatch.setattr(platform, "platform", query)
    ns = dict(gc=gc, calls=calls)
    exec(output, ns)
    ns["entry"](False, record)
    assert not calls
    ns["entry"](True, record)
    assert calls == ["verified", "query", "record", "start"]


def test_platform_warmup_requires_exact_boundary(monkeypatch):
    with pytest.raises(ValueError, match="revision"):
        boot.build_platform_launcher(b"pass")
    for script in (b"pass", b"                baseline = gc.get_freeze_count()\n" * 2):
        monkeypatch.setattr(boot, "GC_LAUNCHER_SHA256", hashlib.sha256(script).hexdigest())
        with pytest.raises(ValueError, match="boundary"):
            boot.build_platform_launcher(script)


@pytest.mark.parametrize(("cpu", "memory", "failure", "result"), [
    (0x4000, 2, "", "adjusted"),
    (0x4000, 2, "set", "restored"),
    (0x4000, 2, "read", "unavailable"),
    (0x4000, 2, "rollback", "restore_failed"),
    (0x20, 5, "", "normal"),
    (0x20, 2, "", "unchanged"),
    (0x4000, 5, "", "unchanged"),
    (0x80, 2, "", "unchanged"),
])
def test_interactive_worker_only_changes_exact_web_defaults(monkeypatch, cpu, memory, failure, result):
    import ctypes
    from unittest.mock import Mock

    kernel = Mock()
    kernel.GetCurrentProcess.return_value = 42
    state = [cpu, memory]

    def get_info(handle, key, page, size):
        assert (handle, key, size) == (42, 0, ctypes.sizeof(page._obj))
        page._obj.value = state[1]
        return failure != "read"

    def set_info(handle, key, page, size):
        assert handle == 42 and key == 0
        if failure in ("set", "rollback"):
            return False
        state[1] = page._obj.value
        return True

    def update(handle, value):
        assert handle == 42 and value in (0x20, 0x4000)
        if value == 0x4000 and failure == "rollback":
            return False
        state[0] = value
        return True

    kernel.GetPriorityClass.side_effect = lambda handle: state[0]
    kernel.SetPriorityClass.side_effect = update
    kernel.GetProcessInformation.side_effect = get_info
    kernel.SetProcessInformation.side_effect = set_info
    monkeypatch.setattr(ctypes, "WinDLL", lambda *args, **kwargs: kernel, raising=False)
    monkeypatch.setattr(sys, "platform", "win32")
    record = Mock()
    boot._interactive_office_worker(record)
    record.assert_called_once_with("office-priority", result=result)
    if result in ("unchanged", "normal", "unavailable"):
        kernel.SetPriorityClass.assert_not_called()
        kernel.SetProcessInformation.assert_not_called()
    if result != "restore_failed":
        assert state == ([32, 5] if result == "adjusted" else [cpu, memory])


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_interactive_overlay_exact_web_entry(monkeypatch, newline):
    source = ("def run(web, record):\n    if web:\n        def serve():\n            if web:\n"
              "                baseline = gc.get_freeze_count()\n        serve()\n").replace("\n", newline).encode()
    with pytest.raises(ValueError, match="revision"):
        boot.build_interactive_launcher(source)
    monkeypatch.setattr(boot, "RECALL_LAUNCHER_SHA256", hashlib.sha256(source).hexdigest())
    output = boot.build_interactive_launcher(source)
    assert output.count(b"\r") == (output.count(b"\n") if newline == "\r\n" else 0)
    assert output.startswith(source.split(b"                baseline")[0])
    assert output.endswith(source[source.index(b"                baseline"):])
    assert output.count(b"_interactive_office_worker(record)") == 2
    with pytest.raises(ValueError, match="revision"):
        boot.build_interactive_launcher(output)
    monkeypatch.setattr(boot, "RECALL_LAUNCHER_SHA256", hashlib.sha256(source * 2).hexdigest())
    with pytest.raises(ValueError, match="boundary"):
        boot.build_interactive_launcher(source * 2)
