"""Open the office MossWork login in the user's default Windows browser."""

import argparse
import ctypes
import http.client
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import re
import subprocess
import time
import urllib.error
import urllib.request
import webbrowser


PORT = 18777
ORIGIN = f"http://127.0.0.1:{PORT}"
FORWARD = f"127.0.0.1:{PORT}:127.0.0.1:28775"
READY_PATH = "/api/health/ready"
logger = logging.getLogger("office_browser")


def cached_browser_arguments(alias):
    # The optional cache is installed beside this per-user launcher. The executable
    # verifies every asset and opens dynamic connections using the enrolled SSH alias.
    folder = Path(__file__).with_name("verified-dashboard")
    if not ((folder / "manifest.json").is_file() and (folder / "assets").is_dir()
            and (folder / "office-web-primary.exe").is_file()):
        return None
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", alias):
        raise ValueError("Use the previously enrolled DGX SSH host alias.")
    return [str(folder / "office-web-primary.exe"), "-assets", str(folder / "assets"),
            "-manifest", str(folder / "manifest.json"), "-ssh-host", alias, "-primary"]


def listener(alias, ssh):
    # Check the listening process before inviting the user to enter a password.
    script = (
        f"$p=@(Get-NetTCPConnection -State Listen -LocalPort {PORT} -ErrorAction SilentlyContinue);"
        "if($p.Count -eq 0){Write-Output null; exit 0};"
        "if($p.Count -ne 1 -or $p[0].LocalAddress -ne '127.0.0.1'){exit 2};"
        "$proc=Get-CimInstance Win32_Process -Filter ('ProcessId='+$p[0].OwningProcess);"
        "$proc | Select-Object ExecutablePath,CommandLine | ConvertTo-Json -Compress"
    )
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True, text=True, check=True, timeout=15, creationflags=subprocess.CREATE_NO_WINDOW,
    )
    proc = json.loads(result.stdout)
    if proc is None:
        return False
    line = (proc["CommandLine"] or "").rstrip()
    cached = cached_browser_arguments(alias)
    if (cached and os.path.normcase(proc["ExecutablePath"] or "") == os.path.normcase(cached[0])
            and line.endswith(" " + subprocess.list2cmdline(cached[1:]))):
        return True
    if (
        os.path.normcase(proc["ExecutablePath"] or "") != os.path.normcase(str(ssh))
        or not line.endswith(f" -L {FORWARD} {alias}")
        or "StrictHostKeyChecking=yes" not in line
    ):
        raise RuntimeError("The local browser port is occupied by a different process.")
    return True


def ssh_arguments(alias):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", alias):
        raise ValueError("Use the previously enrolled DGX SSH host alias.")
    ssh = Path(os.environ["SystemRoot"]) / "System32/OpenSSH/ssh.exe"
    return [
        str(ssh), "-CnNT", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
        "-o", "ForwardAgent=no", "-o", "ExitOnForwardFailure=yes", "-o", "ConnectTimeout=20",
        "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", "-L", FORWARD, alias,
    ]


def start_ssh(args):
    return subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)


def loopback_responds(opener):
    try:
        with opener.open(ORIGIN + READY_PATH, timeout=6) as response:
            response.read(4096)
        return True
    except urllib.error.HTTPError as error:
        # Even a server error proves this forwarding connection carried a response.
        error.close()
        return True
    except (OSError, http.client.HTTPException):
        return False


def fresh_route_ready(ssh, alias):
    # Test the same destination through a second host-key-checked SSH session.
    request = f"GET {READY_PATH} HTTP/1.0\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n".encode("ascii")
    try:
        result = subprocess.run(
            [ssh, "-T", "-o", "StrictHostKeyChecking=yes", "-o", "BatchMode=yes", "-o", "ForwardAgent=no",
             "-o", "ConnectTimeout=10", "-W", "127.0.0.1:28775", alias],
            input=request, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=18, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        head, _, body = result.stdout.partition(b"\r\n\r\n")
        if result.returncode or head.splitlines()[0].split()[1] != b"200" or len(body) > 4096:
            return False
        payload = json.loads(body)
        return (isinstance(payload, dict) and payload.get("ok") is True
                and isinstance(payload.get("checks"), dict) and payload["checks"].get("database") is True)
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        return False


def no_connected_clients(pid):
    # A slow asset download or an employee WebSocket may outlive our health probe.
    command = (
        "$ErrorActionPreference='Stop';"
        f"$clients=@(Get-NetTCPConnection -LocalPort {PORT} | Where-Object {{ "
        f"$_.OwningProcess -eq {int(pid)} -and $_.State -in "
        "'Established','SynReceived','CloseWait','FinWait1','FinWait2' });"
        "Write-Output $clients.Count"
    )
    try:
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
            capture_output=True, timeout=12, creationflags=subprocess.CREATE_NO_WINDOW,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0 and result.stdout.strip() == b"0"


def maintain_forward(process, ssh, alias):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    failures = 0
    while process.poll() is None:
        try:
            process.wait(timeout=15)
            return
        except subprocess.TimeoutExpired:
            pass
        if loopback_responds(opener):
            failures = 0
            continue
        failures += 1
        if failures < 3:
            continue
        failures = 0
        if fresh_route_ready(ssh, alias) and not loopback_responds(opener) and process.poll() is None:
            if no_connected_clients(process.pid):
                logger.info("Reconnecting after two failed probes and a successful separate SSH check; no open clients")
                process.terminate()
                process.wait()
                return
            logger.info("Keeping SSH connection with active clients or unknown connection state")


def serve(alias):
    """Keep this user's loopback forward alive across terminal exits and network reconnects."""
    args = ssh_arguments(alias)
    handler = RotatingFileHandler(
        Path(__file__).with_name("browser-forward-health.log"), maxBytes=65536, backupCount=1,
        encoding="utf-8", delay=True,
    )
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    delay = 2
    while True:
        if listener(alias, args[0]):
            time.sleep(10)
            continue
        start = time.monotonic()
        cached = cached_browser_arguments(alias)
        process = start_ssh(cached or args)
        if cached:
            process.wait()
        else:
            maintain_forward(process, args[0], alias)
        logger.info("Browser connection exited with code %s after %.1f seconds", process.returncode, time.monotonic() - start)
        delay = 2 if time.monotonic() - start >= 60 else min(30, delay * 2)
        time.sleep(delay)


def connect(alias):
    args = ssh_arguments(alias)
    ssh = args[0]
    if not listener(alias, ssh):
        start_ssh(cached_browser_arguments(alias) or args)
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + 40
    while time.monotonic() < deadline:
        try:
            with http.open(ORIGIN + "/api/health/ready", timeout=5) as response:
                ready = json.loads(response.read(4096))
            if ready.get("ok") is True and ready.get("checks", {}).get("database") is True:
                if listener(alias, ssh):
                    return
        except (OSError, urllib.error.HTTPError, ValueError):
            pass
        time.sleep(1)
    raise RuntimeError("The office MossWork server has not responded. Check the private DGX connection.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh-host", required=True)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--serve", action="store_true",
                        help="Maintain the loopback connection for the signed-in Windows user")
    args = parser.parse_args()
    try:
        if args.serve:
            return serve(args.ssh_host)
        connect(args.ssh_host)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        if args.check_only or args.serve:
            parser.exit(1, f"{error}\n")
        ctypes.windll.user32.MessageBoxW(None, str(error), "MossWork", 16)
        return 1
    if not args.check_only:
        webbrowser.open(ORIGIN, new=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
