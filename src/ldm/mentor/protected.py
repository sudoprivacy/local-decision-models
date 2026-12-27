"""Optional synthetic-only Nexus bridge. Never retry a refused request on another path."""

import hashlib
import json
import os
import queue
import subprocess
import threading
from pathlib import Path

from .privacy import _unique_object

_STATUS = {
    "version": 1,
    "revision": 1,
    "enabled": True,
    "mode": "deny",
    "modelMounts": ["/cloud-model"],
    "a2aMounts": [],
    "error": None,
}


def _ready(status):
    return (
        status == _STATUS
        and status["enabled"] is True
        and type(status["revision"]) is int
        and type(status["version"]) is int
    )


def _pin(row):
    p = Path(row["path"]).resolve(strict=True)
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError("invalid_lab_component")
    return str(p)


def _args(manifest):
    conf = json.loads(Path(manifest).read_text("utf-8-sig"), object_pairs_hook=_unique_object)
    if conf["profile"] != "projected-synthetic-v1":
        raise ValueError("invalid_profile")
    args = [_pin(conf["node"]), _pin(conf["bridge"]), "--run-projected-synthetic"]
    env = dict(
        os.environ,
        GATE_BIN=_pin(conf["cohost"]),
        GATE_SHA256=conf["cohost"]["sha256"],
        MENTOR_ADAPTER=_pin(conf["adapter"]),
        MENTOR_ADAPTER_SHA256=conf["adapter"]["sha256"],
        EGRESS_POLICY_MODULE=_pin(conf["policy"]),
        NODE_MODULES=str(Path(conf["modules"]).resolve(strict=True)),
        NEXUS_PROTO_ROOT=str(Path(conf["proto"]).resolve(strict=True)),
    )
    for key in ("NODE_OPTIONS", "NODE_PATH", "NODE_EXTRA_CA_CERTS", "NODE_TLS_REJECT_UNAUTHORIZED"):
        env.pop(key, None)
    return args, env


class ProtectedLab:
    """One worker for sequential, projected proposals. A timeout invalidates the entire session."""

    def __init__(self, manifest):
        self.manifest = manifest
        self._queue = queue.Queue()
        self._proc = None
        self._used = False
        self._lock = threading.Lock()
        self._completed = 0
        self.receipt = None

    def supports(self, payload):
        """Check a public synthetic shape with the pinned SudoCode binary, offline."""
        _, env = _args(self.manifest)
        result = subprocess.run(
            [env["MENTOR_ADAPTER"], "--projected"],
            input=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            env=env,
            capture_output=True,
            timeout=8,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode == 1 and result.stderr.strip() == b'Error: "unknown synthetic projection"':
            return False
        if result.returncode != 0 or len(result.stdout) > 512:
            raise OSError("preflight_failed")
        reply = json.loads(result.stdout, object_pairs_hook=_unique_object)
        if (
            reply != {"configured": "claude-opus-5-5", "examples": 1, "sent": False}
            or reply["sent"] is not False
            or type(reply["examples"]) is not int
        ):
            raise OSError("invalid_preflight")
        return True

    def _reader(self, stream):
        try:
            while True:
                line = stream.readline(65537)
                if not line or len(line) > 65536:
                    break
                self._queue.put(line)
        finally:
            self._queue.put(None)

    def _receive(self, timeout):
        try:
            line = self._queue.get(timeout=timeout)
            if line:
                obj = json.loads(line, object_pairs_hook=_unique_object)
                if type(obj) is dict:
                    return obj
        except (queue.Empty, ValueError, RecursionError):
            pass
        self.close()
        raise OSError("no_gate_response")

    def _exchange(self, data, timeout):
        if self._proc is None:
            raise OSError("lab_closed")
        try:
            with self._lock:
                self._proc.stdin.write(json.dumps(data, ensure_ascii=False).encode("utf-8") + b"\n")
                self._proc.stdin.flush()
                return self._receive(timeout)
        except OSError:
            self.close()
            raise

    def ready(self):
        try:
            return _ready(self._exchange("status", 8).get("status"))
        except OSError:
            return False

    def __call__(self, payload):
        self.receipt = None
        if type(payload) is not dict or set(payload) != {"instruction", "request_id", "targets", "values"}:
            raise ValueError("invalid_projection")
        obj = self._exchange(payload, 48)
        if (
            obj.get("model") != "claude-opus-5-5"
            or type(obj.get("answer")) is not dict
            or obj["answer"].get("request_id") != payload["request_id"]
            or type(obj.get("completed")) is not int
            or obj["completed"] != self._completed + 1
            or any(type(obj.get(k)) is not int or obj[k] < 0 for k in ("elapsed_ms", "provider_ms"))
        ):
            raise ValueError("no_verified_receipt")
        self._completed += 1
        self.receipt = {k: obj[k] for k in ("model", "elapsed_ms", "provider_ms", "completed")}
        return json.dumps(obj["answer"], ensure_ascii=False)

    def __enter__(self):
        if self._used:
            raise RuntimeError("session_used")
        self._used = True
        args, env = _args(self.manifest)
        self._proc = subprocess.Popen(
            args,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        threading.Thread(target=self._reader, args=(self._proc.stdout,), daemon=True).start()
        try:
            hello = self._receive(40)
            if (
                hello.get("ready") is not True
                or hello.get("canary_denied") is not True
                or not _ready(hello.get("status"))
            ):
                raise OSError("gate_not_ready")
            return self
        except BaseException:
            self.close()
            raise

    def close(self):
        if self._proc is None:
            return
        p, self._proc = self._proc, None
        try:
            p.stdin.close()
        except OSError:
            pass
        try:
            p.wait(timeout=8)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        p.stdout.close()

    def __exit__(self, *_):
        self.close()
