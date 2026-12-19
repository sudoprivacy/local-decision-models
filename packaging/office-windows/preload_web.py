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
    block = indent(inspect.getsource(preload_office_imports), " " * 12).splitlines()
    block.append('            _record("office-imports", **preload_office_imports())')
    lines.insert(at, newline.join(block) + newline)
    output = "".join(lines).encode("utf-8")
    compile(output, "<office-launcher>", "exec")
    return output
