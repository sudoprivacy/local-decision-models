"""Use the same isolated middleware path with the pinned hold-message revision."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from office_pair_resident_web import fixture, run  # noqa: E402

if __name__ == "__main__":
    if not __debug__ or "torch" in sys.modules:
        raise RuntimeError("isolated_checks_required")
    fixture.main(run, hold_note=True)
