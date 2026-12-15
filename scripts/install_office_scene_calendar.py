"""Install the booking plugin's pinned pure-Python dependencies for a portable MossWork host.

Run with the host interpreter. A separate Python with pip builds the wheel set.
The live host discovers the versioned directory on its next normal startup.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def probe(packages, target, booking_dates, *, active):
    # Use a new interpreter so that an import cached by the installer cannot pass this check.
    code = """
import importlib, importlib.util, json, site, sys
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
packages, target, module, active = sys.argv[1:]
site.addsitedir(packages)
if active == "no":
    sys.path.append(target)
mods = ("datedelta", "emoji", "multipledispatch", "recognizers_date_time", "recognizers_number",
        "recognizers_number_with_unit", "recognizers_text")
for name in mods:
    if not Path(importlib.import_module(name).__file__).resolve().is_relative_to(Path(target).resolve()):
        raise RuntimeError(f"Host resolves {name} outside the prepared directory")
spec = importlib.util.spec_from_file_location("booking_dates", module)
dates = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dates)
now = datetime(2030, 1, 2, 3, tzinfo=ZoneInfo("Asia/Shanghai"))
if dates.dated_times("\\u660e\\u5929\\u516d\\u70b9", now) != ("2030-01-03T06:00", "2030-01-03T18:00"):
    raise ValueError("Ambiguous time was not preserved")
if dates.dated_times("\\u660e\\u5929\\u4e0b\\u5348\\u516d\\u70b9", now) != ("2030-01-03T18:00",):
    raise ValueError("Explicit evening time did not resolve")
"""
    subprocess.run([sys.executable, "-B", "-c", code, str(packages), str(target), str(booking_dates),
                    "yes" if active else "no"], check=True, timeout=45)


def grant_service_read(path, service_sid, *, directory):
    if service_sid is None:
        return
    if os.name != "nt" or not re.fullmatch(r"S-1-\d+(?:-\d+)+", service_sid):
        raise ValueError("Expected the Windows SID of the existing MossWork service account")
    if path.is_symlink() or path.is_junction():
        raise ValueError("Expected the installed calendar at its original location")
    rights = "(OI)(CI)(RX)" if directory else "(R)"
    subprocess.run(
        [str(Path(os.environ["SystemRoot"]) / "System32/icacls.exe"), str(path), "/grant", f"*{service_sid}:{rights}"],
        check=True, timeout=60, stdout=subprocess.DEVNULL,
    )


def install(packages, lock, booking_dates, pip_python, *, service_sid=None):
    packages = packages.resolve(strict=True)
    booking_dates = booking_dates.resolve(strict=True)
    lock = lock.resolve(strict=True)
    digest = hashlib.sha256(lock.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    target = packages / ("office_scene_calendar_" + digest[:16])
    pointer = packages / "office_scene_calendar.pth"
    contents = (target.name + "\n").encode("ascii")

    if pointer.exists() and pointer.read_bytes() != contents:
        raise ValueError("Host already selects a different calendar release")
    already_active = pointer.exists()
    if not target.exists():
        if already_active:
            raise ValueError("Selected calendar release is missing")
        with tempfile.TemporaryDirectory(dir=packages) as staging:
            built = Path(staging) / "runtime"
            subprocess.run([str(pip_python), "-m", "pip", "--isolated", "--disable-pip-version-check",
                            "install", "--no-input", "--no-compile", "--no-deps", "--require-hashes",
                            "--index-url", "https://pypi.org/simple", "--retries", "1", "--timeout", "15",
                            "--target", str(built), "-r", str(lock)], check=True, timeout=240)
            for wheel in built.glob("*.dist-info/WHEEL"):
                if "Root-Is-Purelib: true" not in wheel.read_text("utf8"):
                    raise ValueError("Expected pure-Python office calendar dependencies")
            probe(packages, built, booking_dates, active=False)
            try:
                built.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
    grant_service_read(target, service_sid, directory=True)
    probe(packages, target, booking_dates, active=already_active)
    if not already_active:
        # Link a complete file without overwriting a selection made by another installation.
        with tempfile.TemporaryDirectory(dir=packages) as staging:
            candidate = Path(staging) / "selection"
            candidate.write_bytes(contents)
            try:
                os.link(candidate, pointer)
            except FileExistsError:
                if pointer.read_bytes() != contents:
                    raise ValueError("Calendar selection changed during preparation")
        probe(packages, target, booking_dates, active=True)
    grant_service_read(pointer, service_sid, directory=False)
    return {"ready_for_host_start": True, "existing_selection": already_active, "lock_sha256": digest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--packages", type=Path, required=True, help="Directory loaded by site.addsitedir at startup")
    parser.add_argument("--pip-python", type=Path, required=True, help="Existing Python with pip")
    parser.add_argument("--service-sid", help="Grant the existing Windows web service account read access to this calendar")
    parser.add_argument("--lock", type=Path, default=root / "packaging/office-windows/scene-booking-calendar.lock")
    parser.add_argument("--booking-dates", type=Path, default=root / "plugins/office-lamp/booking_dates.py")
    args = parser.parse_args()
    print(json.dumps(install(args.packages, args.lock, args.booking_dates, args.pip_python, service_sid=args.service_sid)))


if __name__ == "__main__":
    main()
