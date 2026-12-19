import gc
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packaging" / "office-windows"))
from preload_web import build_launcher, preload_office_imports

SAMPLE = b"""def runserver():
    if True:
        os.environ["MOSSWORK_PRELOAD_OPENAI_RESOURCES"] = "1"
        os.environ["MOSSWORK_PRELOAD_FILE_MODEL_TYPES"] = "1"
        def _record(stage, **data):
            steps.append((stage, data))
        try:
            runpy.run_path(str(launch), run_name='__main__')
        except Exception:
            raise
"""


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
def test_only_preload_once_after_configuration_and_before_serving(newline, monkeypatch):
    src = SAMPLE.replace(b"\n", newline)
    candidate = build_launcher(src)
    assert candidate.count(newline) == candidate.count(b"\n")
    with pytest.raises(ValueError):
        build_launcher(candidate)
    steps = []
    env = {}
    patch_runtime(steps, monkeypatch)

    def launch(path, *, run_name):
        assert env["MOSSWORK_PRELOAD_FILE_MODEL_TYPES"] == env["MOSSWORK_PRELOAD_OPENAI_RESOURCES"] == "1"
        steps.append(("launch", path, run_name))

    ns = dict(steps=steps, os=SimpleNamespace(environ=env), runpy=SimpleNamespace(run_path=launch), launch="app")
    exec(candidate, ns)
    assert steps == []
    ns["runserver"]()
    assert steps[0] == "moss_harness.llm.factory"
    assert steps[-5:-2] == ["octop.infra.server", 2, "freeze"]
    assert steps[-2][0] == "office-imports" and steps[-2][1]["active"]
    assert steps[-1] == ("launch", "app", "__main__")


def patch_runtime(steps, patch):
    patch.setattr(sys, "version_info", (3, 12, 10))
    patch.setattr(importlib, "import_module", steps.append)
    patch.setattr(gc, "collect", steps.append)
    patch.setattr(gc, "freeze", lambda: steps.append("freeze"))
    patch.setattr(gc, "isenabled", lambda: True)


@pytest.mark.parametrize("key", [b"def _record", b"MOSSWORK_PRELOAD_FILE_MODEL_TYPES", b"runpy.run_path"])
def test_reject_unknown_layout(key):
    with pytest.raises(ValueError):
        build_launcher(SAMPLE.replace(key, b"other"))


@pytest.mark.parametrize("disabled", [True, False])
def test_do_not_change_gc_mode_or_touch_unverified_runtime(disabled, monkeypatch):
    steps = []
    patch_runtime(steps, monkeypatch)
    if disabled:
        monkeypatch.setattr(gc, "isenabled", lambda: False)
    else:
        monkeypatch.setattr(sys, "version_info", (3, 13, 0))
    assert preload_office_imports() == {"active": False}
    assert steps == []


def test_failed_import_does_not_freeze_partial_state(monkeypatch):
    steps = []
    patch_runtime(steps, monkeypatch)

    def missing(module):
        raise ImportError(module)

    monkeypatch.setattr(importlib, "import_module", missing)
    with pytest.raises(ImportError):
        preload_office_imports()
    assert steps == []


def test_preserve_launcher_bytes_and_require_exact_entry():
    src = SAMPLE.replace(b", run_name=", b",run_name=").rstrip()
    out = build_launcher(src)
    assert out.endswith(src[src.index(b"            runpy."):])
    assert out.startswith(src[:src.index(b"            runpy.")])
    with pytest.raises(ValueError):
        build_launcher(src.replace(b"str(launch)", b"str(other)"))
