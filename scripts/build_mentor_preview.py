"""Build the local-only synthetic room preview for an isolated MossWork instance."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("__init__", "nine_wire", "local_teacher", "session", "privacy", "preview", "routing", "web")


def build(destination):
    files = {name: ROOT / "plugins/mentor-preview" / name for name in ("main.py", "plugin.yaml")}
    for module in MODULES:
        name = f"mentor/{module}.py"
        files[name] = ROOT / "src/ldm" / name
    with ZipFile(destination, mode="x") as archive:
        for name, path in sorted(files.items()):
            data = path.read_bytes().replace(b"\r\n", b"\n")
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    build(parser.parse_args().destination)
