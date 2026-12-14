"""Measure the office part and the full RTT of each readiness request over a pinned DGX session."""
import argparse
import base64
import json
import re
import shlex
import subprocess
import threading
import time
from pathlib import Path
from queue import Empty, Queue

# The two probes only access the readiness endpoint and an in-process echo.
REMOTE = """
import http.client
import json
import sys
import time

print(json.dumps({"version": 1}), flush=True)
for line in sys.stdin:
    n, kind = json.loads(line)
    if type(n) is not int or kind not in ("echo", "ready"):
        raise ValueError("Invalid probe")
    begin = time.monotonic_ns()
    ok = True
    if kind == "ready":
        conn = http.client.HTTPConnection("127.0.0.1", OFFICE_PORT, timeout=9)
        try:
            conn.request("GET", "/api/health/ready", headers={"Host": "127.0.0.1:18777"})
            response = conn.getresponse()
            payload = json.loads(response.read(8193))
            ok = response.status == 200 and payload["checks"]["database"] is True
        except (OSError, ValueError, KeyError, http.client.HTTPException):
            ok = False
        finally:
            conn.close()
    elapsed = (time.monotonic_ns() - begin) / 1e6
    print(json.dumps({"id": n, "kind": kind, "office_ms": elapsed, "ok": ok}), flush=True)
"""


def check_alias(alias):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", alias):
        raise ValueError("Expected a registered SSH alias")


def read_lines(pipe, queue):
    for line in pipe:
        queue.put(line)
    queue.put(None)


def read_reply(queue, timeout):
    try:
        line = queue.get(timeout=timeout)
    except Empty as exc:
        raise TimeoutError("Timed out waiting for the pinned session") from exc
    if line is None:
        raise OSError("The pinned session closed before responding")
    return json.loads(line)


def probe_command(hop):
    if hop == "dgx":
        return "python3 -u -c " + shlex.quote(REMOTE.replace("OFFICE_PORT", "28775"))
    if hop != "office":
        raise ValueError("Unknown office web endpoint")
    # Pass a fixed script as one ASCII argument to the installed Windows runtime.
    # The authenticated session's stdin stays available for timed requests.
    script = base64.b64encode(REMOTE.replace("OFFICE_PORT", "18775").encode()).decode("ascii")
    return (r'"%LOCALAPPDATA%\MossWork Office Gateway\runtime\python.exe" -B -u -c '
            + f'''"import base64;exec(base64.b64decode('{script}'))"''')


def run(alias, hop, pairs, idle, output):
    check_alias(alias)
    if not 1 <= pairs <= 20 or not 0 <= idle <= 20:
        raise ValueError("Probe limits are 1–20 pairs and 0–20 idle seconds")
    args = ["ssh", "-T", "-o", "StrictHostKeyChecking=yes", "-o", "BatchMode=yes",
            "-o", "ForwardAgent=no", "-o", "ConnectTimeout=20", alias, probe_command(hop)]
    begin = time.monotonic_ns()
    with output.open("x", encoding="utf-8") as log:
        proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                text=True, encoding="utf-8", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            queue = Queue()
            thread = threading.Thread(target=read_lines, args=(proc.stdout, queue), daemon=True)
            thread.start()
            if read_reply(queue, 40) != {"version": 1}:
                raise ValueError("Unexpected probe protocol")
            print(json.dumps({"hop": hop, "setup_ms": round((time.monotonic_ns() - begin) / 1e6, 1)}),
                  file=log, flush=True)
            n = 0
            for pair in range(pairs):
                if pair:
                    time.sleep(idle)
                for kind in (("echo", "ready") if pair % 2 == 0 else ("ready", "echo")):
                    n += 1
                    start = time.monotonic_ns()
                    proc.stdin.write(json.dumps([n, kind]) + "\n")
                    proc.stdin.flush()
                    reply = read_reply(queue, 25)
                    total = (time.monotonic_ns() - start) / 1e6
                    if reply["id"] != n or reply["kind"] != kind or not isinstance(reply["ok"], bool):
                        raise ValueError("Unmatched probe receipt")
                    office = reply["office_ms"]
                    if not isinstance(office, (int, float)) or not 0 <= office <= total:
                        raise ValueError("Inconsistent nested durations")
                    result = dict(pair=pair + 1, kind=kind, ok=reply["ok"], total_ms=round(total, 1),
                                  office_ms=round(office, 1), outside_office_ms=round(total - office, 1))
                    print(json.dumps(result), file=log, flush=True)
            proc.stdin.close()
            if proc.wait(timeout=12) != 0:
                raise RuntimeError("Probe SSH session ended unsuccessfully")
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            proc.stdin.close()
            proc.stdout.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh-host", required=True, help="existing registered SSH alias for the selected hop")
    parser.add_argument("--hop", choices=("dgx", "office"), default="dgx")
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--idle", type=float, default=1)
    parser.add_argument("--output", type=Path, required=True, help="new local private JSONL path")
    args = parser.parse_args()
    run(args.ssh_host, args.hop, args.pairs, args.idle, args.output)
