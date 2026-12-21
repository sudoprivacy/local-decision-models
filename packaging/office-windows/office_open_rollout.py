"""Build the opt-in office dashboard history pilot. Never edits a running service."""

import hashlib
import sys
from importlib import import_module, util

LAUNCHER_SHA = "bdcad29244ff4b3d40d45421474ad634bb21d6e9b3c4aa3e24f1203728f19c4c"
CHAT_SHA = "e7ec6a85b7e7ce475528df92274b0a9b967944886b8299400a4328f9173d997d"
CHAT = "octop.api.routers.chat"


def _source(path):
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError("unexpected source path")
    return path.read_bytes()


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def load_dashboard(folder, releases, helper, observer):
    """Single-worker startup before any router imports. No process-wide search hook."""
    if not sys.dont_write_bytecode or CHAT in sys.modules or CHAT + ".history" in sys.modules:
        raise RuntimeError("requires fresh office bootstrap")
    routers = import_module("octop.api.routers")
    original = releases / "office-context-r1244" / "packages/octop/api/routers/chat"
    default = util.find_spec(CHAT)
    init = original / "__init__.py"
    if not default or default.origin != str(init) or _hash(_source(init).replace(b"\r\n", b"\n")) != CHAT_SHA:
        raise ValueError("unverified chat package")
    route = folder / "history.py"
    if set(folder.iterdir()) != {route} or _source(route) != helper["build_page_overlay"](
            _source(original / "history.py")):
        raise ValueError("unverified history route")
    paths = [str(folder), str(original)]
    spec = util.spec_from_file_location(CHAT, init, submodule_search_locations=paths)
    pkg = util.module_from_spec(spec)
    sys.modules[CHAT] = pkg
    try:
        spec.loader.exec_module(pkg)
        page = sys.modules[CHAT + ".history"]
        if page.__file__ != str(route):
            raise ValueError("unexpected dashboard handler")
        page._office_open_history = observer
        routers.chat = pkg
    finally:
        paths[:] = [str(original)]
    return page


def activate(root, releases, pair, helper, record):
    """A missing switch leaves history handling unchanged on the next page view."""
    owner = sys.modules["octop.infra.agents.dashboard_receipt"]._office_receipt_pilot
    if not owner._enabled():
        return False
    binding = pair["_dashboard"](releases)
    if binding is None or binding[0] != owner._scope:
        return False
    expected = b"office-open-v1 " + _hash(owner._marker).encode()
    marker = root / "open.txt"

    def enabled():
        try:
            return marker.stat().st_size == len(expected) and _source(marker) == expected
        except (OSError, RuntimeError, ValueError):
            return False

    if not enabled():
        return False

    def report(phase, **fields):
        try:
            record("office-open-" + phase, **fields)
        except Exception:
            pass

    observer = helper["OpenOnView"](owner, enabled=enabled, report=report)
    load_dashboard(root / "route", releases, helper, observer)
    return True


def build_launcher(source, driver_sha, helper_sha):
    if _hash(source) != LAUNCHER_SHA:
        raise ValueError("unverified office entry")
    for value in (driver_sha, helper_sha):
        if not isinstance(value, str) or len(value) != 64 or set(value) - set("abcdef0123456789"):
            raise ValueError("invalid pilot digest")
    anchor = b'                record("office-receipt-history-v1", active=bool(_pair_active))'
    if source.count(anchor) != 1:
        raise ValueError("unexpected office launch layout")
    block = f"""
                _open_dir = _read_root.parent / "office-open-{driver_sha[:12]}-{helper_sha[:12]}"
                _open_active = False
                if _pair_active and (_open_dir / "open.txt").is_file():
                    import types as _open_types
                    _open_driver = _open_dir / "office_open_rollout.py"
                    _open_helper = _open_dir / "office_open_history.py"
                    for _file, _sha in ((_open_driver, {driver_sha!r}), (_open_helper, {helper_sha!r})):
                        if _file.resolve(strict=True) != _file or _read_digest(_file.read_bytes()).hexdigest() != _sha:
                            raise RuntimeError("unverified dashboard history pilot")
                    if "office_history_ready" in sys.modules:
                        raise RuntimeError("unexpected history owner")
                    _pair_alias = _open_types.ModuleType("office_history_ready")
                    vars(_pair_alias).update(_pair_boot)
                    sys.modules["office_history_ready"] = _pair_alias
                    try:
                        _open_boot = runpy.run_path(str(_open_helper))
                    finally:
                        del sys.modules["office_history_ready"]
                    _open_active = runpy.run_path(str(_open_driver))["activate"](
                        _open_dir, _read_root.parent, _pair_boot, _open_boot, record)
                record("office-open-history-v1", active=bool(_open_active))
"""
    result = source.replace(anchor, anchor + block.encode())
    compile(result, "office-web.py", "exec")
    return result
