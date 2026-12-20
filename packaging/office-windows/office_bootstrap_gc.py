"""Build an opt-in overlay for the dedicated office 0.0.11 web process.

Leave the portable bootstrap, CLI and import order intact. The output is a
copy of octop/launch.py for the private release directory, never an edit to
the installed package. Use only in a fresh process before serving requests.
"""

import hashlib
import inspect

LAUNCH_SHA256 = "c5687e998b0acb44c5cef573f6a85999d3f1192e59eec5bd222f06186b6487ed"
BOOTSTRAP = "    from octop.infra.setup.tls.store import resolve_tls_paths\n"


def _office_bootstrap_gc(*, role, workers, reload, canonical_configuration):
    """Run after normal web imports, before constructing the application."""
    import gc
    import os
    import sys
    import time

    if (os.environ.get("MOSSWORK_OFFICE_BOOTSTRAP_GC") != "1"
            or sys.platform != "win32" or sys.implementation.name != "cpython"
            or sys.version_info[:3] != (3, 12, 10) or sys.argv[1:2] != ["run"]
            or role != "monolith" or workers != 1 or reload or canonical_configuration is not None
            or not gc.isenabled()):
        return None
    started = time.monotonic()
    gc.collect(2)
    before = gc.get_freeze_count()
    gc.freeze()
    return gc.get_freeze_count() - before, round(1000 * (time.monotonic() - started))


def build_office_launch(source: bytes) -> bytes:
    """Require the byte-identical launch module and a single known import boundary."""
    if hashlib.sha256(source).hexdigest() != LAUNCH_SHA256:
        raise ValueError("unverified office launch module")
    text = source.decode("utf-8").replace("\r\n", "\n")
    if text.count(BOOTSTRAP) != 1:
        raise ValueError("unexpected web bootstrap layout")
    # Claim the first startup even when disabled. A later call might already
    # have active sessions or references from an earlier server lifetime.
    body = (
        "\n    global _office_boot_started\n"
        "    if not _office_boot_started:\n"
        "        _office_boot_started = True\n"
        "        sample = _office_bootstrap_gc(role=role, workers=workers, reload=reload,\n"
        "                                      canonical_configuration=canonical_configuration)\n"
        "        if sample is not None:\n"
        '            logger.info("Office bootstrap objects=%d, elapsed_ms=%d", *sample)\n'
    )
    output = text.replace(BOOTSTRAP, BOOTSTRAP + body) + "\n\n_office_boot_started = False\n"
    output += "\n\n" + inspect.getsource(_office_bootstrap_gc).replace("\r\n", "\n")
    output = output.replace("\n", "\r\n")
    compile(output, "<office-launch>", "exec")
    return output.encode("utf-8")


def serve_with_office_gc(launch, overlay, record):
    """Use only the verified office module and preserve the original entry for other modes."""
    import gc
    import hashlib
    import os
    import runpy
    import sys
    import threading
    import time
    from pathlib import Path

    if sys.argv[1:2] != ["run"]:
        runpy.run_path(str(launch), run_name="__main__")
        return
    portable = "2c82c67e786ab7db48079742f7abe87900130ccdf638374bf37512c19ceeb99c"
    candidate = "cfe1044959106894fea24ccc5e1cf1f8c58fc57bab838bf432cfeac9252b2835"
    if (hashlib.sha256(Path(launch).read_text("utf-8").encode()).hexdigest() != portable
            or {p.name for p in overlay.iterdir()} != {"launch.py"}
            or overlay.is_symlink() or os.path.isjunction(overlay)
            or (overlay / "launch.py").is_symlink()
            or hashlib.sha256((overlay / "launch.py").read_bytes()).hexdigest() != candidate):
        raise ValueError("unverified office web runtime")
    if not sys.dont_write_bytecode or "octop.launch" in sys.modules:
        raise RuntimeError("expected a fresh portable process with bytecode writes disabled")
    os.environ["MOSSWORK_OFFICE_BOOTSTRAP_GC"] = "1"
    runpy.run_path(str(launch), run_name="_office_portable")["_bootstrap"]()
    import octop

    octop.__path__.insert(0, str(overlay))
    baseline = gc.get_freeze_count()

    def observe():
        deadline = time.monotonic() + 175
        while time.monotonic() < deadline:
            moved = gc.get_freeze_count() - baseline
            if moved > 0:
                module = sys.modules.get("octop.launch")
                path = getattr(module, "__file__", None)
                record("office-gc", moved=moved, active=bool(
                    gc.isenabled() and path and Path(path).resolve() == overlay.resolve() / "launch.py"))
                return
            time.sleep(0.5)

    threading.Thread(target=observe, name="office-bootstrap-report", daemon=True).start()
    runpy.run_module("octop", run_name="__main__", alter_sys=True)


def build_gc_launcher(source: bytes) -> bytes:
    """Create the private launcher's replacement, retaining the existing release checks."""
    import ast
    from textwrap import indent

    known = "6e93b25ba26909021e07121d76ae74285b71313ebf191ee9137edf269fc2c9b6"
    if hashlib.sha256(source).hexdigest() != known:
        raise ValueError("unexpected office launcher revision")
    text = source.decode("utf-8")
    lines = text.splitlines(keepends=True)
    call = ast.dump(ast.parse('runpy.run_path(str(launch), run_name="__main__")'))
    points = [i for i, line in enumerate(lines) if line.startswith("            runpy.run_path(")
              and ast.dump(ast.parse(line.strip())) == call]
    if len(points) != 1:
        raise ValueError("unexpected office launch entry")
    index, = points
    newline = "\r\n" if lines[index].endswith("\r\n") else "\n"
    replacement = inspect.getsource(serve_with_office_gc).rstrip() + (
        '\nserve_with_office_gc(launch, root / "web-releases" / "office-gc-r1577", _record)'
    )
    lines[index] = newline.join(indent(replacement, " " * 12).splitlines()) + newline
    output = "".join(lines).encode()
    compile(output, "<office-web>", "exec")
    return output


def _warm_office_platform(record):
    """Prime the stdlib cache used by the SDK for its Windows platform header."""
    import time

    start = time.monotonic()
    try:
        import platform

        active = bool(platform.platform())
    except Exception:
        # Optional startup work must not turn a transient WMI error into an outage.
        active = False
    record("office-platform", active=active, elapsed_ms=round(1000 * (time.monotonic() - start)))


GC_LAUNCHER_SHA256 = "b4c25df1071bb970d7795208dc167a0c80a69df287319c68fb69789d888dae84"


def build_platform_launcher(source: bytes) -> bytes:
    """Warm only the dedicated server, after checking its portable runtime."""
    from textwrap import indent

    if hashlib.sha256(source).hexdigest() != GC_LAUNCHER_SHA256:
        raise ValueError("unexpected office GC launcher revision")
    lines = source.decode("utf-8").splitlines(keepends=True)
    prefix = " " * 16
    points = [i for i, line in enumerate(lines)
              if line.rstrip() == prefix + "baseline = gc.get_freeze_count()"]
    if len(points) != 1:
        raise ValueError("unexpected office platform warmup boundary")
    index, = points
    newline = "\r\n" if lines[index].endswith("\r\n") else "\n"
    helper = inspect.getsource(_warm_office_platform).rstrip() + "\n_warm_office_platform(record)"
    lines.insert(index, newline.join(indent(helper, prefix).splitlines()) + newline)
    output = "".join(lines).encode()
    compile(output, "<office-web>", "exec")
    return output


RECALL_LAUNCHER_SHA256 = "82e8d0fa1d459a8cdbce8dcd8fb3a9c2a9cd6f1180f13fb4fa7f4f69157bae93"


def _interactive_office_worker(record):
    """Normalize only the interactive server's observed background defaults."""
    import ctypes as ct
    import sys
    from ctypes import wintypes as wt

    if sys.platform != "win32":
        return
    background, normal = (0x4000, 2), (0x20, 5)
    try:
        kernel = ct.WinDLL("kernel32", use_last_error=True)

        def api(name, output, *arguments):
            fn = getattr(kernel, name)
            fn.argtypes, fn.restype = arguments, output
            return fn

        handle = api("GetCurrentProcess", wt.HANDLE)()
        get_class = api("GetPriorityClass", wt.DWORD, wt.HANDLE)
        set_class = api("SetPriorityClass", wt.BOOL, wt.HANDLE, wt.DWORD)
        args = (wt.HANDLE, wt.DWORD, ct.c_void_p, wt.DWORD)
        get_info = api("GetProcessInformation", wt.BOOL, *args)
        set_info = api("SetProcessInformation", wt.BOOL, *args)

        def current():
            page = wt.DWORD()
            cpu = get_class(handle)
            if not cpu or not get_info(handle, 0, ct.byref(page), ct.sizeof(page)):
                raise OSError("cannot inspect web scheduling")
            return cpu, page.value

        def apply(pair):
            cpu, value = pair
            page = wt.DWORD(value)
            if not set_class(handle, cpu):
                raise OSError("cannot set web priority")
            if current()[1] != value and not set_info(handle, 0, ct.byref(page), ct.sizeof(page)):
                raise OSError("cannot set web memory priority")
            if current() != pair:
                raise OSError("scheduling readback mismatch")

        prior = current()
        if prior != background:
            record("office-priority", result="normal" if prior == normal else "unchanged")
            return
        try:
            apply(normal)
        except OSError:
            try:
                apply(prior)
            except OSError:
                record("office-priority", result="restore_failed")
            else:
                record("office-priority", result="restored")
            return
    except (AttributeError, OSError):
        # An optional scheduling hint must never prevent the web server starting.
        record("office-priority", result="unavailable")
        return
    record("office-priority", result="adjusted")


def build_interactive_launcher(source: bytes) -> bytes:
    """Embed the optional policy in the verified web-only path, after bootstrap."""
    from textwrap import indent

    if hashlib.sha256(source).hexdigest() != RECALL_LAUNCHER_SHA256:
        raise ValueError("unexpected office web revision")
    lines = source.decode("utf-8").splitlines(keepends=True)
    prefix = " " * 16
    points = [i for i, line in enumerate(lines) if line.rstrip() == prefix + "baseline = gc.get_freeze_count()"]
    if len(points) != 1:
        raise ValueError("unexpected server entry boundary")
    index, = points
    newline = "\r\n" if lines[index].endswith("\r\n") else "\n"
    helper = inspect.getsource(_interactive_office_worker).rstrip() + "\n_interactive_office_worker(record)"
    lines.insert(index, newline.join(indent(helper, prefix).splitlines()) + newline)
    output = "".join(lines).encode()
    compile(output, "<office-web>", "exec")
    return output
