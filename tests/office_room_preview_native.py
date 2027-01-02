"""Opt-in rehearsal using the real preview middleware and a trusted synthetic worker.

The caller supplies an already started, isolated stdio worker. No login, endpoint,
secret, room state or model selection is accepted from the test utterances.
"""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic_ns


def _exchange(process, packet):
    process.stdin.write(json.dumps(packet, allow_nan=False).encode("ascii") + b"\n")
    process.stdin.flush()
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            line = pool.submit(process.stdout.readline, 65537).result(timeout=16)
        except TimeoutError:
            process.kill()
            process.wait(timeout=10)
            raise
    if not line.endswith(b"\n") or len(line) > 65536:
        raise ValueError("invalid_rehearsal_frame")
    return json.loads(line)


def rehearse(web_python, worker, texts, *, timings=None):
    """Return private UI replies, in order. Never turn partial or invalid replies into a pass."""
    if not __debug__:
        raise RuntimeError("assertions_required")
    if not texts or any(type(t) is not str or not t.strip() or not t.isprintable() for t in texts):
        raise ValueError("invalid_rehearsal_inputs")
    client = Path(__file__).with_name("office_counted_preview_client.py")
    if timings is not None and (type(timings) is not list or timings):
        raise ValueError("expected_empty_timing_list")
    replies, seen, measurements = [], set(), []
    with subprocess.Popen(
        [web_python, "-I", "-B", str(client)], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as web:
        try:
            other = _exchange(web, [texts[0], "other"])
            cron = _exchange(web, [texts[0], "cron"])
            assert "原来的" in other["text"] and "一条简短文字" in cron["text"]
            for text in texts:
                start = monotonic_ns()
                packet = _exchange(web, [text, "turn"])["payload"]
                assert set(packet) == {"schema", "text", "request_id", "synthetic_preview"}
                assert packet["text"] == text and packet["synthetic_preview"] is True
                assert packet["request_id"] not in seen
                seen.add(packet["request_id"])
                sent = monotonic_ns()
                response = _exchange(worker, packet)
                received = monotonic_ns()
                assert response["request_id"] == packet["request_id"]
                assert response["synthetic_preview"] is True
                assert all(response[k] is False for k in ("executed", "scheduled", "cloud"))
                result = _exchange(web, response)["text"]
                done = monotonic_ns()
                elapsed_ms = round((done - start) / 1e6)
                assert result.startswith("**合成房间 · 仅预览**\n\n")
                assert result.startswith(response["message"] + "\n\n")
                assert "未操作设备，未创建预约。" in result and result.count("办公室设备助手") == 1
                replies.append((result, elapsed_ms))
                # This span includes transport and worker processing, not just inference.
                measurements.append((sent - start, received - sent, done - received))
        finally:
            web.stdin.close()
            try:
                rc = web.wait(timeout=10)
                assert rc == 0
            except subprocess.TimeoutExpired:
                web.kill()
                web.wait()
                raise
    if timings is not None:
        timings.extend(measurements)
    return replies
