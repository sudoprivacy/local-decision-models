"""Check the single-module overlay with a fresh synthetic package."""

import sys
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packaging" / "office-windows"))
import office_recorder_release as release  # noqa: E402


def test_launcher(monkeypatch):
    launcher = b"if True:\n" + release.ANCHOR + b"\n"
    monkeypatch.setattr(release, "LAUNCHER", sha256(launcher).hexdigest())
    result = release.build(launcher)
    assert result.count(release.ANCHOR) == 1
    assert result.index(b"_rec_file =") < result.index(release.ANCHOR)
    with pytest.raises(ValueError):
        release.build(result)
    for text in (launcher + release.ANCHOR, b""):
        monkeypatch.setattr(release, "LAUNCHER", sha256(text).hexdigest())
        with pytest.raises(ValueError):
            release.build(text)


@pytest.fixture
def layout(tmp_path, monkeypatch):
    base = tmp_path / "office-context-r1244/packages/octop/infra/history/recorder.py"
    base.parent.mkdir(parents=True)
    base.write_bytes(b"value = 1")
    monkeypatch.setattr(release, "ORIGINAL", sha256(base.read_bytes()).hexdigest())
    candidate = b"value = 2"
    monkeypatch.setattr(release, "CANDIDATE", sha256(candidate).hexdigest())
    target = tmp_path / ("office-recorder-" + release.CANDIDATE[:16]) / "recorder.py"
    target.parent.mkdir()
    target.write_bytes(candidate)
    parent = None
    for name in ("octop", "octop.infra", "octop.infra.history"):
        module = ModuleType(name)
        module.__path__ = [str(base.parent)]
        monkeypatch.setitem(sys.modules, name, module)
        if parent is not None:
            setattr(parent, name.split(".")[-1], module)
        parent = module
    monkeypatch.delitem(sys.modules, "octop.infra.history.recorder", raising=False)
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    scope = dict(sys=sys, _read_root=tmp_path / "agents", _read_find=find_spec, _read_digest=sha256)
    return scope, base, target


def test_select_only_verified_module(layout):
    scope, base, target = layout
    before = list(sys.path)
    exec(release.block(), scope)
    assert find_spec("octop.infra.history.recorder").origin == str(target)
    assert scope["_history_pkg"].__path__ == [str(target.parent), str(base.parent)]
    assert sys.path == before


@pytest.mark.parametrize("case", ["prior", "new", "extra", "loaded", "cache", "wrong", "missing"])
def test_bad_layout_refuses_activation(layout, monkeypatch, case):
    scope, base, target = layout
    if case == "prior":
        base.write_bytes(b"altered")
    elif case == "new":
        target.write_bytes(b"altered")
    elif case == "extra":
        target.with_name("shadow.py").write_bytes(b"")
    elif case == "loaded":
        monkeypatch.setitem(sys.modules, "octop.infra.history.recorder", ModuleType("stale"))
    elif case == "cache":
        monkeypatch.setattr(sys, "dont_write_bytecode", False)
    elif case == "wrong":
        scope["_read_find"] = lambda name: None
    elif case == "missing":
        target.unlink()
    with pytest.raises((RuntimeError, FileNotFoundError)):
        exec(release.block(), scope)
    assert sys.modules["octop.infra.history"].__path__ == [str(base.parent)]
