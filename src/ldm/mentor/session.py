"""Reuse one host-key checked SSH connection across a preview session."""

import json
import queue
import shlex
import subprocess
import threading
from pathlib import Path
from time import perf_counter


def worker(*, observed=False, review=False):
    """Only reviewed modules go into the command. Input arrives separately on stdin."""
    sources = [
        Path(__file__).with_name(name + ".py").read_text(encoding="utf8")
        for name in ("nine_wire", "local_teacher")
    ]
    extension = ""
    if observed:
        # Only the separate operator distribution contains this adapter.
        sources.append(Path(__file__).with_name("trial_wire.py").read_text(encoding="utf8"))
        sources.append("run = observed_runner(run, synthetic_room, LAMPS)")
    if observed or review:
        sources.append(Path(__file__).with_name("power_review.py").read_text(encoding="utf8"))
        extension = f'methods["power_check"] = lambda text: power_check(text, LAMPS, _complete, explain={not observed})'
    return (
        "\n".join(sources)
        + """
import sys
def pair(data):
    # Preserve ordering and model independence, eliminate only the WAN round trip.
    nine = run(data["text"])
    then = perf_counter()
    try:
        review = suggest(data["review"])
    except Exception:
        review = None
    return {"nine":nine,"review":review,"review_ms":round((perf_counter()-then)*1000)}

methods = {"nine":run, "teacher":suggest, "pair":pair}
"""
        + extension
        + """
print('{"ready":true}')
for line in sys.stdin:
    try:
        request = json.loads(line)
        started = perf_counter()
        fn = methods[request["kind"]]
        result = fn(request["input"])
        print(json.dumps({"out": result, "ms": round((perf_counter()-started)*1000)}))
    except Exception:
        print('{"failed":true}')
"""
    )


class Session:
    @staticmethod
    def _program():
        return worker()

    def __init__(self):
        self._proc = None
        self._responses = queue.Queue()
        self.samples = []
        self.setup_ms = 0

    def _reader(self, stream):
        for raw in stream:
            self._responses.put(raw)
        self._responses.put(None)

    def _next(self, timeout):
        try:
            raw = self._responses.get(timeout=timeout)
            if not raw or len(raw) > 65536:
                raise ValueError("no_response")
            return json.loads(raw)
        except (ValueError, queue.Empty) as exc:
            self.close()
            raise OSError("probe_unavailable") from exc

    def _start(self):
        start = perf_counter()
        remote = "python3 -I -B -u -c " + shlex.quote(self._program())
        self._proc = subprocess.Popen(
            [
                "ssh",
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=yes",
                "-o",
                "Compression=yes",
                "-o",
                "ConnectTimeout=10",
                "-o",
                "ServerAliveInterval=15",
                "-o",
                "ServerAliveCountMax=2",
                "dgx-office",
                remote,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        threading.Thread(target=self._reader, args=(self._proc.stdout,), daemon=True).start()
        if self._next(25) != {"ready": True}:
            self.close()
            raise OSError("invalid_hello")
        self.setup_ms = round((perf_counter() - start) * 1000)

    def connected(self):
        return self._proc is not None and self._proc.poll() is None

    def paired(self, text, review):
        result = self("pair", {"text": text, "review": dict(review, local_review=True)})
        if type(result) is not dict or set(result) != {"nine", "review", "review_ms"}:
            raise ValueError("invalid_pair")
        self.samples[-1]["复核毫秒"] = result["review_ms"]
        return result["nine"], result["review"]

    def __call__(self, kind, data):
        if self._proc is None:
            raise OSError("session_not_started")
        start = perf_counter()
        self._proc.stdin.write(json.dumps({"kind": kind, "input": data}).encode() + b"\n")
        self._proc.stdin.flush()
        response = self._next({"nine": 60, "teacher": 30, "pair": 90, "power_check": 30}[kind])
        if "out" not in response:
            raise ValueError("probe_failed")
        self.samples.append(
            {
                "模型": {"nine": "9B", "teacher": "30B", "pair": "9B + 30B", "power_check": "30B 复审"}[kind],
                "DGX毫秒": response["ms"],
                "含传输毫秒": round((perf_counter() - start) * 1000),
            }
        )
        return response["out"]

    def close(self):
        if self._proc is not None:
            proc, self._proc = self._proc, None
            try:
                proc.stdin.close()
            except OSError:
                pass
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            proc.stdout.close()

    def __enter__(self):
        self._start()
        return self

    def __exit__(self, *_):
        self.close()


class PreviewSession(Session):
    """Synthetic inventory plus local review, with no office snapshot reader."""

    @staticmethod
    def _program():
        return worker(review=True)


def connect(stack, factory=Session):
    """Only retry the initial handshake, before submitting any turn."""
    try:
        return stack.enter_context(factory())
    except OSError:
        return stack.enter_context(factory())
