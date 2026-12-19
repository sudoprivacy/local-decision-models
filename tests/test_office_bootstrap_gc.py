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
