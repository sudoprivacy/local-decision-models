"""Single native field executor behind the enrolled turn service's private pipes."""

import hashlib
import json
import secrets
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Both separately reviewed executors implement the same full-discovery _reader.
# Other field releases retain their original one-command process.
SINGLE_LAMP_RELEASE = "665b781442f22d1e765bce910979ab9c42d0c389dd1c87505542713d847035df"
NAMED_LAMP_RELEASE = "87e8b84f894aa2333f02ec5739a4c1976307afe4ac4ed27bb6d736036e8ce427"
SUPPORTED_FIELD_RELEASES = {SINGLE_LAMP_RELEASE, NAMED_LAMP_RELEASE}


_PARTIAL = object()
_SAMPLE = object()


class NativeFieldProcess:
    def __init__(self, cli, config_path):
        self.cli = list(cli)
        self.config_path = str(config_path)
        self.lock = threading.Lock()
        self._hint_guard = threading.Lock()
        self._hint_done = None
        self.io = ThreadPoolExecutor(max_workers=1, thread_name_prefix="office-field-pipe")
        self.process = None

    @staticmethod
    def supports(cli):
        return (len(cli) == 5 and cli[1] == "-B" and Path(cli[2]).name == "field_cli.py"
                and cli[4] in SUPPORTED_FIELD_RELEASES)

    def start(self):
        self.process = subprocess.Popen(
            [*self.cli, "--serve", self.config_path],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    def __enter__(self):
        self.start()
        return self

    def close_process(self, *, abort):
        process = self.process
        self.process = None
        if process is None:
            return
        try:
            if abort:
                process.kill()
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass  # The child may have exited while a response was in flight.
            try:
                process.wait(timeout=6)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        finally:
            process.stdout.close()

    def __exit__(self, *_):
        with self.lock:
            self.close_process(abort=False)
        self.io.shutdown(wait=True)

    @staticmethod
    def reply(process, marker=None, *, partial_marker=None, sample_marker=None):
        line = process.stdout.readline(131073)
        if len(line) > 131072 or not line.endswith(b"\n"):
            raise ValueError("Missing native field receipt")
        data = json.loads(line)
        if marker is not None and data == {"power_ack": marker}:
            return None
        if sample_marker is not None and data == {"power_sample": sample_marker}:
            return _SAMPLE
        if partial_marker is not None and data == {"group_partial": partial_marker}:
            return _PARTIAL
        if not isinstance(data, list) or len(data) != 3:
            raise ValueError("Invalid native field receipt")
        code, out, trace = data
        if type(code) is not int or not isinstance(out, str) or not isinstance(trace, str):
            raise ValueError("Invalid native field receipt")
        return code, out.encode(), trace.encode()

    @classmethod
    def exchange(cls, process, frame, marker=None):
        process.stdin.write(frame)
        process.stdin.flush()
        return cls.reply(process, marker)

    def _claim_pipe(self, *, hint=False, group=False, deadline=None):
        # Only a speculative identity hint is safe to wait for. A real turn
        # (including its name read) must still reject concurrent checked writes.
        with self._hint_guard:
            if self.lock.acquire(blocking=False):
                if hint:
                    self._hint_done = threading.Event()
                return True
            done = self._hint_done if group else None
        if done is None:
            return False
        # Wait for this hint only, within its existing freshness window. Never
        # reuse its marker or retry an exchange. The group verifies its own state.
        remaining = min(.250, deadline - time.monotonic())
        return (remaining > 0 and done.wait(remaining) and time.monotonic() < deadline
                and self.lock.acquire(blocking=False))

    def probe_while_reading(self, read, target, *, elapsed=None, previous=None, require_marker=False):
        """Overlap independent identity checks on the enrolled private pipe."""
        # An identity hint is unusable without the matching private marker.
        # Ordinary callers still need the name rows when the pipe is busy.
        if self.cli[-1] != NAMED_LAMP_RELEASE or not self._claim_pipe(hint=require_marker):
            return (None, None) if require_marker else (read(target), None)
        try:
            if self.process is None or self.process.poll() is not None:
                return (None, None) if require_marker else (read(target), None)
            marker = secrets.token_hex(16)
            payload = {"prepare_gateway": marker}
            if previous is not None:
                # Private pipe only. Never include credentials or command arguments.
                payload["alongside_names"] = previous
            frame = json.dumps(payload).encode() + b"\n"
            started = time.perf_counter()

            def probe():
                reply = self.exchange(self.process, frame)
                if elapsed is not None:
                    elapsed["probe"] = round(1000 * (time.perf_counter() - started))
                return reply

            pending = self.io.submit(probe)
            try:
                rows = read(target)
                if elapsed is not None:
                    elapsed["names"] = round(1000 * (time.perf_counter() - started))
            finally:
                # Drain even when name resolution failed. A probe has no command
                # arguments or token, and its reply must never reach a later turn.
                try:
                    result = pending.result(timeout=8)
                    if result != (0, marker.encode(), b""):
                        raise ValueError("Unverified power gateway")
                except (TimeoutError, OSError, ValueError):
                    self.close_process(abort=True)
                    raise
            if elapsed is not None:
                elapsed["both"] = round(1000 * (time.perf_counter() - started))
            return rows, marker
        finally:
            with self._hint_guard:
                self.lock.release()
                if require_marker:
                    self._hint_done.set()
                    self._hint_done = None

    def run_command(self, command, *, input, capture_output, timeout, on_power_ack=None, gateway_probe=None,
                    checked_lamp=None, checked_group=None, on_group_partial=None, on_power_sample=None):
        # A concurrent turn may use its original process *before* dispatch.
        # A dispatched operation is never retried after a missing reply.
        deadline = time.monotonic() + timeout if checked_group is not None else None
        if command[:len(self.cli)] != self.cli or not self._claim_pipe(
                group=checked_group is not None, deadline=deadline):
            if checked_lamp is not None or checked_group is not None:
                # A one-shot command lacks the resident name verifier.
                raise ValueError("Checked lamp requires its private worker")
            return subprocess.run(command, input=input, capture_output=capture_output, timeout=timeout)
        try:
            if self.process is None or self.process.poll() is not None:
                self.close_process(abort=False)
                self.start()
            args = command[len(self.cli):]
            payload = {"args": args, "token": input.decode().rstrip("\r\n")}
            if gateway_probe is not None and args[-5:-4] == ["set-power"] and self.cli[-1] == NAMED_LAMP_RELEASE:
                payload["gateway_probe"] = gateway_probe
            if checked_lamp is not None:
                if "gateway_probe" not in payload:
                    raise ValueError("Missing checked lamp probe")
                # Never make this a valid legacy wire command. An older worker
                # must fail before seeing any executable arguments.
                payload["checked_args"] = payload.pop("args")
                payload["checked_lamp"] = checked_lamp
            if checked_group is not None:
                if (self.cli[-1] != NAMED_LAMP_RELEASE or checked_lamp is not None or gateway_probe is not None
                        or len(args) != 3 or args[0] != "set-group-power"):
                    raise ValueError("Invalid signed group transport")
                # An old executor cannot dispatch this frame. The new one must
                # independently reconstruct and match all arguments first.
                payload["group_digest"] = hashlib.sha256(json.dumps(payload.pop("args")).encode()).hexdigest()
                payload["checked_group"] = checked_group
            marker = None
            observes_power = args[-5:-4] == ["set-power"] or (len(args) == 3 and args[0] == "set-group-power")
            if on_power_ack is not None and observes_power and self.cli[-1] == NAMED_LAMP_RELEASE:
                marker = payload["observe_power"] = secrets.token_hex(16)
            if on_power_sample is not None:
                if marker is None or not isinstance(checked_lamp, dict) or "baseline" not in checked_lamp:
                    raise ValueError("Lamp sample requires an observed signed baseline")
                payload["observe_sample"] = True
            if on_group_partial is not None:
                if marker is None or checked_group is None:
                    raise ValueError("Member progress requires an observed signed group")
                payload["observe_partial"] = True
            frame = json.dumps(payload, ensure_ascii=checked_group is None).encode() + b"\n"
            if len(frame) > 8192 and "observe_sample" in payload:
                del payload["observe_sample"]
                on_power_sample = None
                frame = json.dumps(payload).encode() + b"\n"
            if len(frame) > 8192 and "observe_partial" in payload:
                # Optional progress must never displace a previously valid frame.
                del payload["observe_partial"]
                on_group_partial = None
                frame = json.dumps(payload, ensure_ascii=False).encode() + b"\n"
            if checked_group is not None and len(frame) > 8192:
                raise ValueError("Oversized signed group")
            if deadline is None:
                deadline = time.monotonic() + timeout
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(command, timeout)
            pending = self.io.submit(self.exchange, self.process, frame, marker)
            try:
                result = pending.result(remaining)
                if result is None:
                    # Only this signed group may yield one intermediate observation.
                    # Drain the original pipe, keeping the original deadline and send.
                    partial_marker = marker if on_group_partial is not None else None
                    final = self.io.submit(self.reply, self.process, partial_marker=partial_marker,
                                           sample_marker=marker if on_power_sample is not None else None)
                    try:
                        on_power_ack()
                    except Exception:
                        # Even a disconnected web client must drain the native reply.
                        pass
                    result = final.result(max(0, deadline - time.monotonic()))
                    if result is _PARTIAL or result is _SAMPLE:
                        final = self.io.submit(self.reply, self.process)
                        try:
                            (on_group_partial if result is _PARTIAL else on_power_sample)()
                        except Exception:
                            pass
                        result = final.result(max(0, deadline - time.monotonic()))
                code, out, trace = result
            except TimeoutError:
                self.close_process(abort=True)
                raise subprocess.TimeoutExpired(command, timeout) from None
            except (OSError, ValueError):
                self.close_process(abort=True)
                raise
            return subprocess.CompletedProcess(command, code, out, trace)
        finally:
            self.lock.release()
