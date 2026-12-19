"""Build the office-only MossWork startup variant before accepting any sessions.

The caller pins the original launcher and the installed packages, retains the
original bytes for rollback, and switches the dedicated web worker when idle.
No application, session or checkpoint data is cached by this helper.
"""

import ast
import inspect
from textwrap import indent


def preload_office_imports():
    """Run exactly once in the 3.12 office launcher, before loading the app."""
    import gc
    import sys
    import time
    from importlib import import_module

    if sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 12) or not gc.isenabled():
        return {"active": False}
    started = time.monotonic()
    for module in (
        "moss_harness.llm.factory",
        "moss_harness.backends.workspace",
        "moss_harness.skills.catalog",
        "octop.infra.gateway.process.processor",
        "octop.infra.gateway.ws.ws_hub",
        "moss_memory.core",
        "moss_memory.storage.backends.sqlite_checkpoint",
        "langgraph.pregel._loop",
        "langchain_core.messages",
        "octop.infra.server",
    ):
        import_module(module)
    imported = time.monotonic()
    # Collect transient import cycles before moving the bootstrap heap out of
    # the generational scan. New requests and objects stay subject to normal GC.
    gc.collect(2)
    before = gc.get_freeze_count()
    gc.freeze()
    return {
        "active": True,
        "moved": gc.get_freeze_count() - before,
        "import_ms": round(1000 * (imported - started)),
        "collect_ms": round(1000 * (time.monotonic() - imported)),
    }


def serve_office_web(launch, record):
    """Preload only after the portable runtime has installed its .pth and DLL paths."""
    import hashlib
    import runpy
    import sys
    from pathlib import Path

    # Only the verified portable 0.0.11 'run' entry has this bootstrap contract.
    # All other CLI modes and future launchers retain their own main function.
    expected = "2c82c67e786ab7db48079742f7abe87900130ccdf638374bf37512c19ceeb99c"
    if sys.argv[1:2] != ["run"] or hashlib.sha256(Path(launch).read_text("utf-8").encode()).hexdigest() != expected:
        runpy.run_path(str(launch), run_name="__main__")
        return
    portable = runpy.run_path(str(launch), run_name="_office_portable")
    portable["_bootstrap"]()
    record("office-imports", **preload_office_imports())
    sys.argv = [sys.argv[0], *sys.argv[1:]]
    runpy.run_module("octop", run_name="__main__", alter_sys=True)


def build_launcher(source: bytes) -> bytes:
    """Embed the tested function in the private launcher, without extra search paths."""
    text = source.decode("utf-8")
    newline = "\r\n" if "\r\n" in text else "\n"
    lines = text.splitlines(keepends=True)
    call = ast.dump(ast.parse('runpy.run_path(str(launch), run_name="__main__")'))
    matches = [
        i for i, line in enumerate(lines)
        if line.startswith("            runpy.run_path(") and ast.dump(ast.parse(line.strip())) == call
    ]
    if len(matches) != 1 or "preload_office_imports" in text:
        raise ValueError("Unexpected office launcher entry")
    at = matches[0]
    for literal in ("MOSSWORK_PRELOAD_FILE_MODEL_TYPES", "MOSSWORK_PRELOAD_OPENAI_RESOURCES", "def _record("):
        if not any(literal in line for line in lines[:at]):
            raise ValueError("Office import configuration missing")
    helpers = inspect.getsource(preload_office_imports) + "\n" + inspect.getsource(serve_office_web)
    block = indent(helpers, " " * 12).splitlines()
    block.append("            serve_office_web(launch, _record)")
    lines[at] = newline.join(block) + newline
    output = "".join(lines).encode("utf-8")
    compile(output, "<office-launcher>", "exec")
    return output
