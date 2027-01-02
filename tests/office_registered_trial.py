"""Run the synthetic employee side of the room/scene pipe with the pinned field tree."""

import argparse
import importlib
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("field", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--catalog-only", action="store_true")
    options.add_argument("--kit")
    args = parser.parse_args()
    field = args.field.resolve(strict=True)
    destination = args.output.resolve()
    if (
        not __debug__
        or not sys.flags.isolated
        or destination.exists()
        or any(destination.is_relative_to(project) for project in (ROOT, field))
    ):
        raise ValueError("isolated_test_and_new_private_output_required")
    sys.path[:0] = [
        str(d)
        for d in (
            ROOT / "tests",
            field / "src",
            field / "scripts",
            field / "tests",
            ROOT / "scripts",
            field / "plugins/office-lamp",
            field / "packaging/office-windows",
        )
    ]
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    with redirect_stdout(sys.stderr):
        # Loading this fixture verifies the clean field revision. Only the
        # fixture's temporary keys and loopback gateway are used for the test.
        lab = importlib.import_module("office_registered_delivery")
        if Path(importlib.import_module("ldm").__file__).resolve().parents[2] != field:
            raise RuntimeError("unexpected_field")
        if args.catalog_only:
            doc = lab.catalog()
            destination.mkdir(mode=0o700)
            for name, data in (
                ("room0.json", doc),
                ("input.jsonl", [[doc, [t for t, _, _ in lab.script()]]]),
            ):
                payload = lab.svc.encoded(data)
                with (destination / name).open("xb") as f:
                    f.write(payload)
                print(name, lab.svc.sha(payload))
            return 0
        os.environ.update(LDM_ROOM_KIT_SHA256=args.kit, LDM_ROOM_PRIVATE_OUTPUT=str(destination))
        lab.svc.session_key(args.kit, lab.svc.sha(lab.svc.encoded(lab.catalog())), **lab.FLAGS)
        return pytest.main(
            [
                "-s",
                "-o",
                "addopts=",
                "--noconftest",
                "-p",
                "no:cacheprovider",
                "-q",
                "--tb=short",
                lab.__file__,
            ]
        )


if __name__ == "__main__":
    sys.exit(main())
