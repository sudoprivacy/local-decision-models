"""Build the dependency-free, read-only DGX lamp advice worker."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

FILES = (
    "__init__",
    "local_teacher",
    "native_power",
    "nine_wire",
    "pair_coverage",
    "pair_review",
    "power_review",
    "power_selection",
    "preview",
    "privacy",
    "routing",
    "session",
    "trial_wire",
)
ENTRY = b"import sys\nfrom mentor.native_power import serve\nserve(sys.stdin.buffer, sys.stdout.buffer)\n"


def build(destination):
    base = Path(__file__).resolve().parents[1] / "src" / "ldm" / "mentor"
    files = {"__main__.py": ENTRY}
    for name in FILES:
        src = (base / f"{name}.py").read_text(encoding="utf8")
        files[f"mentor/{name}.py"] = src.encode("utf8")
    with ZipFile(destination, "x") as bundle:
        for name, content in files.items():
            item = ZipInfo(name)
            item.create_system = 3
            item.external_attr = 0o600 << 16
            bundle.writestr(item, content, compress_type=ZIP_DEFLATED, compresslevel=9)
    return hashlib.sha256(Path(destination).read_bytes()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    print(build(parser.parse_args().destination))
