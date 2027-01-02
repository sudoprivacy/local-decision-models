"""Loopback group experiment with the release's actual review and messaging code.

The test parent acts as the simulated operator and must validate the prompt.
No simulation result is used as an employee or hardware approval.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from office_keep_resident_web import ask, fixture, session  # noqa: E402


def run(web, native, row, directory):
    assert row["arm"] == "candidate" and row["room_options"] is True
    turn = session.Turn(
        row["text"],
        row["room"],
        Path(row["catalog"]),
        row["catalog_pin"],
        row["kit_pin"],
        lambda packet: ask("planner", packet),
        lambda query: ask("reviewer", query),
        room_options=True,
        named_groups=True,
    )
    return fixture.run(
        web, native, row, directory, resident=turn, group_review=lambda card: ask("card", card)
    )


if __name__ == "__main__":
    if not __debug__ or "torch" in sys.modules:
        raise RuntimeError("isolated_checks_required")
    fixture.main(run)
