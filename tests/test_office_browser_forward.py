import importlib.util
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

source = Path(__file__).resolve().parents[1] / "packaging/office-windows/open_office_browser.py"
spec = importlib.util.spec_from_file_location("office_forward", source)
forward = importlib.util.module_from_spec(spec)
spec.loader.exec_module(forward)


@pytest.mark.parametrize(("local", "fresh", "terminated"), [
    ([False, False, False, False], True, True),
    ([False, False, False, True], True, False),
    ([False, False, False], False, False),
    ([False, False, True], True, False),
])
def test_forward_reconnects_only_after_confirming_a_working_replacement(monkeypatch, local, fresh, terminated):
    process = Mock()
    process.poll.return_value = None
    process.wait.side_effect = [subprocess.TimeoutExpired("ssh", 15)] * 3 + [0]
    monkeypatch.setattr(forward, "loopback_responds", Mock(side_effect=local))
    monkeypatch.setattr(forward, "fresh_route_ready", Mock(return_value=fresh))
    forward.maintain_forward(process, "ssh", "dgx-office")
    assert process.terminate.call_count == int(terminated)


@pytest.mark.parametrize(("response", "expected"), [
    (b'HTTP/1.0 200 OK\r\n\r\n{"ok":true,"checks":{"database":true}}', True),
    (b'HTTP/1.0 503 Unavailable\r\n\r\n{"ok":false}', False),
    (b'HTTP/1.1 200 OK\r\n\r\n{"ok":true,"checks":{"database":false}}', False),
    (b"", False),
])
def test_fresh_ssh_must_read_the_registered_web_service(monkeypatch, response, expected):
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0, raising=False)
    run = Mock(return_value=subprocess.CompletedProcess([], 0, response))
    monkeypatch.setattr(subprocess, "run", run)
    assert forward.fresh_route_ready("ssh", "dgx-office") is expected
    args = run.call_args.args[0]
    assert args[-3:] == ["-W", "127.0.0.1:28775", "dgx-office"]
    assert "StrictHostKeyChecking=yes" in args and "BatchMode=yes" in args
