"""Build (without installing) the dedicated Office startup overlay for chat.

Run the preload once, after ordinary imports and inside the existing single-worker
bootstrap guard.  Never rebuild a Pydantic schema in a request or a background
thread.  Keep the original overlay intact for rollback.
"""

import hashlib
import inspect
from textwrap import indent


def _preload_office_chat() -> int | None:
    """Resolve lazy imports and schemas only. No model instances or requests."""
    import time
    from importlib import import_module

    start = time.perf_counter()
    try:
        for name in (
            "octop.infra.metrics",
            "octop.infra.history.recorder",
            "octop.infra.history.trajectory.turn_context",
            "octop.infra.agents.conversation_mode",
        ):
            import_module(name)
        from openai.types.chat.chat_completion import ChatCompletion, Choice
        from openai.types.chat.chat_completion_message import ChatCompletionMessage
        from openai.types.completion_usage import CompletionUsage

        for schema in (ChatCompletion, Choice, ChatCompletionMessage, CompletionUsage):
            if schema.model_rebuild() is False:
                return None
        for name in (
            "langchain_core.messages.block_translators.langchain_v0",
            "langchain_core.tracers.context",
            "langchain_core.tracers.run_collector",
            "langchain_core.tracers.stdout",
        ):
            import_module(name)
    except Exception:
        # On dependency drift leave the ordinary first-use imports in place.
        return None
    return round(1000 * (time.perf_counter() - start))


def build_chat_preload(
    launcher: bytes, overlay: bytes, *, expected_launcher_sha256: str
) -> tuple[bytes, bytes]:
    """Produce a matched launcher and launch.py from the operator-pinned pair."""
    if hashlib.sha256(launcher).hexdigest() != expected_launcher_sha256:
        raise ValueError("unexpected office launcher")
    old = b'root / "web-releases" / "office-gc-r1577"'
    digest = hashlib.sha256(overlay).hexdigest().encode("ascii")
    pin = b'candidate = "' + digest + b'"'
    if launcher.count(old) != 1 or launcher.count(pin) != 1:
        raise ValueError("unexpected office overlay or pin")
    text = overlay.decode("utf-8").replace("\r\n", "\n")
    boundary = "    started = time.monotonic()\n    gc.collect(2)\n"
    if (
        text.count(boundary) != 1
        or text.count("def _office_bootstrap_gc(") != 1
        or text.count("if not _office_boot_started:") != 1
        or text.count("    gc.freeze()") != 1
        or "_preload_office_chat" in text
        or not text.index("def _office_bootstrap_gc(") < text.index(boundary) < text.index("    gc.freeze()")
    ):
        raise ValueError("unexpected office bootstrap")
    hook = indent(inspect.getsource(_preload_office_chat), "    ") + (
        "\n    elapsed = _preload_office_chat()\n"
        "    if elapsed is None:\n"
        '        logger.info("Office chat preload skipped")\n'
        "    else:\n"
        '        logger.info("Office chat preload elapsed_ms=%d", elapsed)\n'
    )
    candidate = text.replace(boundary, hook + boundary).replace("\n", "\r\n").encode("utf-8")
    new_pin = b'candidate = "' + hashlib.sha256(candidate).hexdigest().encode("ascii") + b'"'
    updated = launcher.replace(pin, new_pin).replace(old, b'root / "web-releases" / "office-chat-r2323"')
    compile(candidate, "<office-chat-overlay>", "exec")
    compile(updated, "<office-web>", "exec")
    return updated, candidate
