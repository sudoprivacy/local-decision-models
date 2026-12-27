"""Carry forward an existing employee dashboard opt-in after testing a new plugin.

Run on an idle host with the two approved archive digests. A dry run is the
default. This touches only the UI read/receipt marker, never a control grant.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile


def _checked(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("expected regular file")
    return path.read_bytes()


def _manifest(archive, expected, installed=None):
    data = _checked(archive)
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("release digest mismatch")
    with ZipFile(io.BytesIO(data)) as bundle:
        names = bundle.namelist()
        if len(set(names)) != len(names) or not {"main.py", "plugin.yaml"} <= set(names):
            raise ValueError("invalid release contents")
        if installed is not None:
            if installed.is_symlink() or not installed.is_dir():
                raise ValueError("expected installed office plugin")
            for name in names:
                if not name or any(c in name for c in "\\/:") or name in {".", ".."}:
                    raise ValueError("expected flat release")
                if _checked(installed / name) != bundle.read(name):
                    raise ValueError("installed release mismatch")
        data = bundle.read("plugin.yaml")
        if b"id: office-lamp" not in data.splitlines():
            raise ValueError("expected office-lamp")
        return data


def _mark(manifest, digest):
    return b"dashboard-v1 " + hashlib.sha256(manifest + b"\0" + digest).hexdigest().encode()


def refresh(home, prior, prior_sha, release, release_sha, *, apply=False):
    """Refuse initial enrollment, a changed employee binding, or an active trial."""
    conf = home / ".mosswork"
    installed = home / "state" / "plugins" / "office-lamp"
    marker = conf / "office-lamp-dashboard.txt"
    previous = _manifest(prior, prior_sha)
    current = _manifest(release, release_sha, installed)

    def inspect():
        for name in ("office-lamp-history-read.txt", "office-native-review.json", "office-lamp-advice.txt"):
            path = conf / name
            if path.exists() or path.is_symlink():
                raise ValueError("separate experiment in progress")
        policy = json.loads(_checked(conf / "office-lamp-binding.json"))
        digest = hashlib.sha256(json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()).hexdigest().encode()
        if _checked(conf / "office-lamp-identity.txt") != b"udp-v1 " + digest:
            raise ValueError("employee registration changed")
        if _checked(installed / "plugin.yaml") != current:
            raise ValueError("release changed")
        return _checked(marker), _mark(previous, digest), _mark(current, digest)

    observed, old, new = inspect()
    if observed == new:
        return "current"
    if observed != old:
        raise ValueError("prior dashboard opt-in not found for this binding")
    if not apply:
        return "ready"
    scratch = marker.with_name(f".dashboard-{uuid4().hex}.tmp")
    with scratch.open("xb") as f:
        f.write(new)
    try:
        if inspect() != (old, old, new):
            raise ValueError("configuration changed during qualification")
        os.replace(scratch, marker)
    finally:
        scratch.unlink(missing_ok=True)
    if inspect() != (new, old, new):
        raise ValueError("marker verification failed")
    return "updated"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("prior_sha")
    parser.add_argument("release", type=Path)
    parser.add_argument("release_sha")
    parser.add_argument("--apply", action="store_true")
    print(refresh(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
