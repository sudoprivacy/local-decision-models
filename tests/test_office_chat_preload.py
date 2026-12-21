"""Cold-start hook and byte-pinned launch pair for the dedicated office web worker."""

import hashlib
import logging
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    from office_chat_preload import _preload_office_chat, build_chat_preload
finally:
    sys.path.pop(0)


OVERLAY = b"""import gc
import time

_office_boot_started = False
def begin(enabled):
    global _office_boot_started
    if not _office_boot_started:
        _office_boot_started = True
        _office_bootstrap_gc(enabled)

def _office_bootstrap_gc(enabled):
    if not enabled:
        return
    started = time.monotonic()
    gc.collect(2)
    gc.freeze()
"""


def launcher_for(source):
    pin = hashlib.sha256(source).hexdigest()
    return (
        f'candidate = "{pin}"\n'
        'overlay = root / "web-releases" / "office-gc-r1577"\n'
        'assert sha256((overlay / "launch.py").read_bytes()).hexdigest() == candidate\n'
    ).encode()


def build(source=OVERLAY, launcher=None):
    if launcher is None:
        launcher = launcher_for(source)
    return build_chat_preload(launcher, source, expected_launcher_sha256=hashlib.sha256(launcher).hexdigest())


def boot(enabled):
    _, candidate = build()
    env = {"logger": Mock(spec=logging.Logger)}
    exec(candidate, env)
    env["gc"] = Mock()
    with patch("importlib.import_module", side_effect=ImportError("private detail")) as load:
        env["begin"](enabled)
        env["begin"](True)
    return env, load


def test_optional_dependency_failure_keeps_boot_and_does_not_retry_or_log_error():
    env, load = boot(True)
    load.assert_called_once_with("octop.infra.metrics")
    env["gc"].collect.assert_called_once_with(2)
    env["gc"].freeze.assert_called_once_with()
    env["logger"].info.assert_called_once_with("Office chat preload skipped")


def test_no_preload_for_ineligible_or_already_running_worker():
    env, load = boot(False)
    load.assert_not_called()
    env["gc"].freeze.assert_not_called()
    env["logger"].info.assert_not_called()


def test_launcher_keeps_integrity_check_and_original_overlay(tmp_path):
    launcher, candidate = build()
    assert build(OVERLAY.replace(b"\n", b"\r\n")) == (launcher, candidate)
    original = tmp_path / "web-releases" / "office-gc-r1577" / "launch.py"
    original.parent.mkdir(parents=True)
    original.write_bytes(OVERLAY)
    target = original.parents[1] / "office-chat-r2323" / "launch.py"
    target.parent.mkdir()
    target.write_bytes(candidate)
    env = {"sha256": hashlib.sha256, "root": tmp_path}
    exec(launcher, env)
    assert original.read_bytes() == OVERLAY
    target.write_bytes(OVERLAY)
    with pytest.raises(AssertionError):
        exec(launcher, env)


def test_require_exact_pair_and_single_insertion_point():
    old = launcher_for(OVERLAY)
    with pytest.raises(ValueError, match="launcher"):
        build_chat_preload(old + b"\n", OVERLAY, expected_launcher_sha256=hashlib.sha256(old).hexdigest())
    with pytest.raises(ValueError, match="overlay"):
        build(OVERLAY + b"\n", old)
    with pytest.raises(ValueError, match="overlay"):
        build(launcher=old + old)
    for bad in (b"gc.freeze()", b"if not _office_boot_started:", b"gc.collect(2)"):
        with pytest.raises(ValueError, match="bootstrap"):
            build(OVERLAY.replace(bad, b"pass"))
    with pytest.raises(ValueError, match="bootstrap"):
        build(build()[1])


def test_sdk_preload_before_gc_never_sends_a_request():
    pytest.importorskip("octop.infra.metrics")
    pytest.importorskip("langchain_core")
    pytest.importorskip("openai")
    from openai.types.chat.chat_completion import ChatCompletion

    _, candidate = build()
    env = {"logger": Mock(spec=logging.Logger)}
    exec(candidate, env)
    env["gc"] = Mock()
    events = []
    env["gc"].freeze.side_effect = lambda: events.append("freeze")
    env["logger"].info.side_effect = lambda *args: events.append(args)
    with patch("socket.socket.connect", side_effect=AssertionError) as connect:
        env["begin"](True)
        env["begin"](True)
        connect.assert_not_called()
        assert len(events) == 2
        assert events[0][0] == "Office chat preload elapsed_ms=%d"
        assert events[0][1] >= 0
        assert events[1] == "freeze"
        example = ChatCompletion.model_validate(
            {
                "id": "synthetic",
                "model": "test",
                "object": "chat.completion",
                "created": 1,
                "choices": [
                    {"finish_reason": "stop", "index": 0, "message": {"role": "assistant", "content": "ok"}}
                ],
            }
        )
        assert example.choices[0].message.content == "ok"
        with patch.object(ChatCompletion, "model_rebuild", return_value=False):
            assert _preload_office_chat() is None
