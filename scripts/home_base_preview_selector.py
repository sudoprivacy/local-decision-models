"""Build a single-turn selector for a pinned office worker and a separate room preview.

The office host already verifies the selector and provides one frame on stdin.
No fallback is possible. Never import the two workers into the same interpreter.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

_LIMIT = 16384
_PREVIEW = {"schema", "text", "request_id", "synthetic_preview"}
_RESPONSE = {
    "schema",
    "request_id",
    "binding",
    "synthetic_preview",
    "message",
    "executed",
    "scheduled",
    "cloud",
}


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _validate_pins(original, preview):
    if original == preview or any(
        type(v) is not str or not re.fullmatch("[0-9a-f]{64}", v) for v in (original, preview)
    ):
        raise ValueError("distinct_worker_digests_required")


def _unique(items):
    if len(dict(items)) != len(items):
        raise ValueError("duplicate_field")
    return dict(items)


def _parse(line, limit):
    if len(line) > limit or not line.endswith(b"\n") or line.count(b"\n") != 1 or b"\r" in line:
        raise ValueError("expected_one_frame")
    packet = json.loads(line.decode("utf8"), object_pairs_hook=_unique)
    if type(packet) is not dict:
        raise ValueError("expected_object")
    return packet


def _is_preview(packet):
    if "synthetic_preview" not in packet:
        # Leave all non-preview schemas to their existing validators.
        return False
    if (
        set(packet) != _PREVIEW
        or packet["synthetic_preview"] is not True
        or packet["schema"] != "residential.review_power.v1"
        or type(packet["request_id"]) is not str
        or not re.fullmatch("[0-9a-f]{32}", packet["request_id"])
        or type(packet["text"]) is not str
        or not packet["text"].strip()
        or len(packet["text"]) > 300
        or any(ord(c) < 32 for c in packet["text"])
        or "<|" in packet["text"]
    ):
        raise ValueError("invalid_preview")
    return True


def _check_answer(request, answer):
    binding = _digest(json.dumps(request, sort_keys=True, separators=(",", ":")).encode())
    if (
        set(answer) != _RESPONSE
        or answer["schema"] != request["schema"]
        or answer["request_id"] != request["request_id"]
        or answer["binding"] != binding
        or answer["synthetic_preview"] is not True
        or any(answer[k] is not False for k in ("cloud", "scheduled", "executed"))
        or type(answer["message"]) is not str
        or not answer["message"].strip()
    ):
        raise ValueError("unbound_preview")


def _worker(directory, pin, synthetic):
    name = "review-preview" if synthetic else "review-power"
    path = directory / f"{name}-{pin}.pyz"
    for item in (directory, path):
        info = item.lstat()
        if stat.S_ISLNK(info.st_mode) or (
            os.name == "posix" and (info.st_uid != os.getuid() or info.st_mode & 0o077)
        ):
            raise ValueError("private_worker_required")
    if not stat.S_ISREG(info.st_mode) or info.st_size > 8 * 1024 * 1024 or _digest(path.read_bytes()) != pin:
        raise ValueError("worker_mismatch")
    return path


def route(raw, directory, original, preview, *, room_directory=None):
    _validate_pins(original, preview)
    packet = _parse(raw, _LIMIT)
    synthetic = _is_preview(packet)
    pin = preview if synthetic else original
    worker = _worker(directory, pin, synthetic)
    command = [sys.executable, "-I", "-u", "-B", str(worker)]
    if synthetic and room_directory is not None:
        if not room_directory.is_absolute():
            raise ValueError("absolute_room_directory_required")
        command.extend(["--directory", str(room_directory)])
    # Reap the child before the enclosing host's 15-second deadline.
    result = subprocess.run(
        command, input=raw, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=14, check=True
    )
    _worker(directory, pin, synthetic)
    answer = _parse(result.stdout, 65536)
    if synthetic:
        _check_answer(packet, answer)
    elif "synthetic_preview" in answer:
        raise ValueError("unexpected_preview")
    return result.stdout


def one_turn(directory, original, preview):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--directory", type=Path)
    room_directory = parser.parse_args().directory
    try:
        raw = sys.stdin.buffer.read(_LIMIT + 1)
        response = route(raw, directory, original, preview, room_directory=room_directory)
    except (ValueError, TypeError, RecursionError, OSError, subprocess.SubprocessError):
        response = b'{"error":"unavailable"}\n'
    sys.stdout.buffer.write(response)


def build(destination: Path, original: str, preview: str):
    """Build only the selector. Store each worker under its independent digest."""
    from home_base_pack import _write
    from home_base_prepare import private_path

    _validate_pins(original, preview)
    private_path(destination)
    files = {
        "__main__.py": (
            "import sys\nfrom pathlib import Path\nfrom room_selector import one_turn\n"
            f"one_turn(Path(sys.argv[0]).absolute().parent, {original!r}, {preview!r})\n"
        ).encode(),
        "room_selector.py": Path(__file__).read_bytes(),
    }
    stream = io.BytesIO()
    with ZipFile(stream, "w") as bundle:
        for name, content in files.items():
            item = ZipInfo(name)
            item.create_system = 3
            item.external_attr = 0o600 << 16
            bundle.writestr(item, content, compress_type=ZIP_DEFLATED, compresslevel=9)
    data = stream.getvalue()
    _write(destination, data)
    return _digest(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--original", required=True)
    parser.add_argument("--preview", required=True)
    print(build(**vars(parser.parse_args())))
