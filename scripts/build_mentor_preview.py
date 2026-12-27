"""Build a local-only preview or a separate, opt-in synthetic comparison plugin."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("__init__", "nine_wire", "local_teacher", "session", "privacy", "preview", "routing", "web")


def build(destination, *, projected=False):
    plugin = "mentor-projected" if projected else "mentor-preview"
    files = {name: ROOT / "plugins" / plugin / name for name in ("main.py", "plugin.yaml")}
    if projected:
        files["base.py"] = ROOT / "plugins/mentor-preview/main.py"
    for module in MODULES + (("protected", "comparison") if projected else ()):
        name = f"mentor/{module}.py"
        files[name] = ROOT / "src/ldm" / name
    with ZipFile(destination, mode="x") as archive:
        for name, path in sorted(files.items()):
            data = path.read_bytes().replace(b"\r\n", b"\n")
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--projected", action="store_true", help="Build the separate synthetic-only comparison plugin"
    )
    args = parser.parse_args()
    build(args.destination, projected=args.projected)
