"""Build the dependency-free, read-only DGX lamp advice worker."""

import argparse
import ast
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


def _study_source(src):
    """Swap just the prompt at build time, keeping the normal worker byte-identical."""
    text = Path(__file__).with_name("mentor_pair_study.txt").read_text(encoding="utf8").strip()
    fields = [
        node.value
        for node in ast.parse(src).body
        if isinstance(node, ast.Assign)
        and any(isinstance(name, ast.Name) and name.id == "PROMPT" for name in node.targets)
    ]
    if len(fields) != 1 or not text:
        raise ValueError("invalid_study_prompt")
    original = ast.get_source_segment(src, fields[0])
    replacement = '"""' + text + '"""'
    if not original or src.count(original) != 1 or ast.literal_eval(replacement) != text:
        raise ValueError("invalid_study_prompt")
    return src.replace(original, replacement, 1)


def build(destination, *, pair_study=False):
    base = Path(__file__).resolve().parents[1] / "src" / "ldm" / "mentor"
    files = {"__main__.py": ENTRY}
    for name in FILES:
        src = (base / f"{name}.py").read_text(encoding="utf8")
        if pair_study and name == "pair_coverage":
            src = _study_source(src)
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
    parser.add_argument(
        "--pair-study",
        action="store_true",
        help="Use the experimental two-lamp prompt for offline comparisons",
    )
    args = parser.parse_args()
    print(build(args.destination, pair_study=args.pair_study))
