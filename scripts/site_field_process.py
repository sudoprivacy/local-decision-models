"""Single native field executor behind the enrolled turn service's private pipes."""

import json
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


# Both separately reviewed executors implement the same full-discovery _reader.
# Other field releases retain their original one-command process.
SINGLE_LAMP_RELEASE = "665b781442f22d1e765bce910979ab9c42d0c389dd1c87505542713d847035df"
NAMED_LAMP_RELEASE = "87e8b84f894aa2333f02ec5739a4c1976307afe4ac4ed27bb6d736036e8ce427"
SUPPORTED_FIELD_RELEASES = {SINGLE_LAMP_RELEASE, NAMED_LAMP_RELEASE}


class NativeFieldProcess:
    def __init__(self, cli, config_path):
        self.cli = list(cli)
        self.config_path = str(config_path)
        self.lock = threading.Lock()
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
    def exchange(process, frame):
        process.stdin.write(frame)
        process.stdin.flush()
        line = process.stdout.readline(131073)
        if len(line) > 131072 or not line.endswith(b"\n"):
            raise ValueError("Missing native field receipt")
        code, out, trace = json.loads(line)
        if type(code) is not int or not isinstance(out, str) or not isinstance(trace, str):
            raise ValueError("Invalid native field receipt")
        return code, out.encode(), trace.encode()

    def run_command(self, command, *, input, capture_output, timeout):
        # A concurrent turn may use its original process *before* dispatch.
        # A dispatched operation is never retried after a missing reply.
        if command[:len(self.cli)] != self.cli or not self.lock.acquire(blocking=False):
            return subprocess.run(command, input=input, capture_output=capture_output, timeout=timeout)
        try:
            if self.process is None or self.process.poll() is not None:
                self.close_process(abort=False)
                self.start()
            args = command[len(self.cli):]
            frame = json.dumps({"args": args, "token": input.decode().rstrip("\r\n")}).encode() + b"\n"
            pending = self.io.submit(self.exchange, self.process, frame)
            try:
                code, out, trace = pending.result(timeout)
            except TimeoutError:
                self.close_process(abort=True)
                raise subprocess.TimeoutExpired(command, timeout) from None
            except (OSError, ValueError):
                self.close_process(abort=True)
                raise
            return subprocess.CompletedProcess(command, code, out, trace)
        finally:
            self.lock.release()
