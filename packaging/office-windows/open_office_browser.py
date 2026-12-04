"""Open the office MossWork login in the user's default Windows browser."""

import argparse
import ctypes
import json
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
    if (
        os.path.normcase(proc["ExecutablePath"] or "") != os.path.normcase(str(ssh))
        or not line.endswith(f" -L {FORWARD} {alias}")
        or "StrictHostKeyChecking=yes" not in line
    ):
        raise RuntimeError("The local browser port is occupied by a different process.")
    return True


def connect(alias):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", alias):
        raise ValueError("Use the previously enrolled DGX SSH host alias.")
    ssh = Path(os.environ["SystemRoot"]) / "System32/OpenSSH/ssh.exe"
    if not listener(alias, ssh):
        args = [
            str(ssh), "-CnNT", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
            "-o", "ForwardAgent=no", "-o", "ExitOnForwardFailure=yes", "-o", "ConnectTimeout=20",
            "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=6", "-L", FORWARD, alias,
        ]
        subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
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
    args = parser.parse_args()
    try:
        connect(args.ssh_host)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        if args.check_only:
            parser.exit(1, f"{error}\n")
        ctypes.windll.user32.MessageBoxW(None, str(error), "MossWork", 16)
        return 1
    if not args.check_only:
        webbrowser.open(ORIGIN, new=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
