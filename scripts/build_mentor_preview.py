"""Build one of the isolated MossWork planning and acceptance plugins."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
MODULES = (
    "__init__",
    "nine_wire",
    "local_teacher",
    "session",
    "privacy",
    "preview",
    "routing",
    "web",
    "power_review",
    "power_selection",
)


def build(destination, *, projected=False, trial=False, office=False):
    if sum((trial, projected, office)) > 1:
        raise ValueError("incompatible_plugins")
    if office:
        directory = ROOT / "plugins/mentor-office-preview"
        return _archive(destination, {n: directory / n for n in ("main.py", "plugin.yaml", "protocol.py")})
    if trial:
        files = {
            name: ROOT / "plugins/mentor-trial" / name for name in ("main.py", "plugin.yaml", "bridge.py")
        }
        return _archive(destination, files)
    plugin = "mentor-projected" if projected else "mentor-preview"
    files = {name: ROOT / "plugins" / plugin / name for name in ("main.py", "plugin.yaml")}
    if projected:
        files["base.py"] = ROOT / "plugins/mentor-preview/main.py"
    for module in MODULES + (("protected", "comparison") if projected else ()):
        name = f"mentor/{module}.py"
        files[name] = ROOT / "src/ldm" / name
    _archive(destination, files)


def _archive(destination, files):
    with ZipFile(destination, mode="x") as archive:
        for name, path in sorted(files.items()):
            data = path.read_bytes().replace(b"\r\n", b"\n")
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--projected", action="store_true", help="Build the separate synthetic-only comparison plugin"
    )
    modes.add_argument("--trial", action="store_true", help="Build just the supervised one-turn interface")
    modes.add_argument("--office", action="store_true", help="Build the office synthetic-room client only")
    args = parser.parse_args()
    build(**vars(args))
