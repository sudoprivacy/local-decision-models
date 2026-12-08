import runpy
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

link = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "packaging/office-windows/office_link.py")
)
arguments = link["arguments"]


@pytest.mark.parametrize("mode", ["status", "control", "web_scored_control"])
def test_web_forward_requires_opt_in_and_preserves_existing_routes(mode):
    profile = {"site_ssh": "example-office", "mode": mode}
    previous = arguments(profile)
    web_route = "127.0.0.1:18768:127.0.0.1:18768"
    assert web_route not in previous
    assert arguments({**profile, "forward_web_ui": False}) == previous
    assert arguments({**profile, "forward_web_ui": True}) == [
        *previous[:-1], "-R", web_route, profile["site_ssh"]
    ]
    assert "ExitOnForwardFailure=yes" in previous
    assert "StrictHostKeyChecking=yes" in previous


@pytest.mark.parametrize("value", ["true", 1, None])
def test_web_forward_rejects_ambiguous_opt_in(value):
    with pytest.raises(ValueError, match="boolean"):
        arguments({"site_ssh": "example-office", "mode": "control", "forward_web_ui": value})


@pytest.mark.parametrize("field", ["local_status_port", "local_control_port", "local_model_port"])
def test_web_forward_cannot_share_another_service_port(field):
    with pytest.raises(ValueError, match="conflicts"):
        arguments({"site_ssh": "example-office", "mode": "control", "forward_web_ui": True, field: 18768})


def test_web_scored_control_uses_only_the_two_site_endpoints():
    profile = {"site_ssh": "example-office", "mode": "web_scored_control", "local_status_port": 18775}
    result = arguments(profile)
    assert result[result.index("-L"):] == [
        "-L", "127.0.0.1:18775:127.0.0.1:18774", "-L", "127.0.0.1:18773:127.0.0.1:18770", "example-office",
    ]
    assert "127.0.0.1:18769:127.0.0.1:18769" in arguments({**profile, "mode": "control"})
    with pytest.raises(ValueError, match="Unexpected"):
        arguments({**profile, "local_model_port": 18769})


def test_existing_link_changes_only_the_console_action(monkeypatch, tmp_path):
    pythonw = tmp_path / "pythonw.exe"
    pythonw.touch()
    monkeypatch.setattr(sys, "executable", str(tmp_path / "python.exe"))
    ssh = tmp_path / "With a space" / "ssh.exe"
    args = arguments({"site_ssh": "office-test", "mode": "status"})
    executable, background = link["background_action"](ssh, args)
    assert executable == pythonw
    assert background[4:] == [str(ssh), *args]
    tree = ET.fromstring(link["task_xml"]("S-1-5-21", ssh, args))
    timers = ET.tostring(tree.find("{*}Triggers"))
    assert link["migrate_action"](tree, ssh, args, executable, background)
    assert tree.findtext(".//{*}Exec/{*}Arguments") == subprocess.list2cmdline(background)
    assert ET.tostring(tree.find("{*}Triggers")) == timers
    assert not link["migrate_action"](tree, ssh, args, executable, background)
    tree.find(".//{*}Exec/{*}Arguments").text += " unexpected"
    with pytest.raises(ValueError, match="Scheduled action differs"):
        link["migrate_action"](tree, ssh, args, executable, background)

    calls = []
    def capture(argv, **kwargs):
        calls.append((argv, kwargs))
        return 255

    monkeypatch.setattr(subprocess, "call", capture)
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    monkeypatch.setattr(sys, "argv", ["-c", *background[4:]])
    with pytest.raises(SystemExit) as result:
        exec(background[3], {})
    assert result.value.code == 255
    assert calls == [([str(ssh), *args], dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                             stderr=subprocess.DEVNULL, creationflags=0x08000000))]
