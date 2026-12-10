"""Compare a stock local dashboard build with public immutable assets served inside the office."""

import argparse
import base64
import concurrent.futures
import hashlib
import http.client
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import zlib


ASSET = re.compile(r"[A-Za-z0-9_.-]+\.[A-Za-z0-9_-]{8}\.(?:js|mjs|css)\Z")


def compare_office_assets(items):
    def compare(job):
        index, (name, expected) = job
        if not ASSET.fullmatch(name):
            raise ValueError("unexpected asset name")
        conn = http.client.HTTPConnection("127.0.0.1", 28775, timeout=20)
        try:
            conn.request("GET", "/assets/" + name, headers={"Accept-Encoding": "identity"})
            with conn.getresponse() as response:
                directives = {field.strip().lower() for field in response.getheader("Cache-Control", "").split(",")}
                if response.status != 200 or not {"public", "immutable"} <= directives:
                    return None
                body = response.read(8 * 1024 * 1024 + 1)
                if len(body) <= 8 * 1024 * 1024 and hashlib.sha256(body).hexdigest() == expected:
                    return index
        finally:
            conn.close()
        return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        return [index for index in pool.map(compare, enumerate(items)) if index is not None]


def prepare(assets, output, host):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", host):
        raise ValueError("use the enrolled DGX SSH alias")
    items = sorted((p.name, hashlib.sha256(p.read_bytes()).hexdigest())
                   for p in assets.iterdir() if ASSET.fullmatch(p.name) and p.is_file()
                   and p.stat().st_size <= 8 * 1024 * 1024)
    if not 1 <= len(items) <= 1000:
        raise ValueError("no supported stock dashboard build")
    packed = base64.b64encode(zlib.compress(json.dumps(items).encode())).decode("ascii")
    source = (
        "import base64,concurrent.futures,hashlib,http.client,json,re,zlib\n"
        + f"ASSET=re.compile({ASSET.pattern!r})\n"
        + inspect.getsource(compare_office_assets)
        + f"\nprint(json.dumps(compare_office_assets(json.loads(zlib.decompress(base64.b64decode({packed!r}))))))\n"
    )
    result = subprocess.run(
        ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=20",
         host, "python3 -u -"], input=source.encode(), capture_output=True, check=True, timeout=240,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    confirmed = json.loads(result.stdout)
    if not confirmed or any(type(i) is not int or not 0 <= i < len(items) for i in confirmed):
        raise ValueError("no verified immutable assets")
    manifest = dict(items[i] for i in confirmed)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as f:
        f.write(json.dumps(manifest, indent=2).encode())
        name = f.name
    try:
        os.replace(name, output)
    finally:
        Path(name).unlink(missing_ok=True)
    print(f"{len(manifest)}/{len(items)} immutable dashboard assets matched the office origin")
    return manifest


def bundle(assets, manifest, runtime, destination):
    """Materialize a reproducible per-user installation from verified public assets."""
    if destination.exists():
        existing = json.loads((destination / "manifest.json").read_bytes())
        if existing != manifest or (destination / "office-web-primary.exe").read_bytes() != runtime.read_bytes():
            raise ValueError("different bundle at destination; stage the new release in a fresh directory")
        for name, expected in manifest.items():
            if hashlib.sha256((destination / "assets" / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"installed asset changed: {name}")
        return
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "verified-dashboard"
        (staged / "assets").mkdir(parents=True)
        for name, expected in manifest.items():
            body = (assets / name).read_bytes()
            if hashlib.sha256(body).hexdigest() != expected:
                raise ValueError(f"local asset changed since office verification: {name}")
            (staged / "assets" / name).write_bytes(body)
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
        shutil.copyfile(runtime, staged / "office-web-primary.exe")
        staged.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ssh-host", default="dgx-office")
    parser.add_argument("--bundle-dir", type=Path, help="stage the verified dashboard and the Windows runtime together")
    parser.add_argument("--runtime", type=Path, help="compiled office-web-primary.exe to include in the bundle")
    args = parser.parse_args()
    if bool(args.bundle_dir) != bool(args.runtime):
        parser.error("--bundle-dir and --runtime must be supplied together")
    manifest = prepare(args.assets, args.output, args.ssh_host)
    if args.bundle_dir:
        bundle(args.assets, manifest, args.runtime, args.bundle_dir)
