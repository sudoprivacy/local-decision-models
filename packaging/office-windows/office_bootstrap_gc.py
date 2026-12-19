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
