"""Isolated MossWork interpreter. Only the parent owns inference pipes."""

import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / n) for n in ("tests", "scripts", "src")]

import home_base_keep_session as session  # noqa: E402
import office_keep_web as fixture  # noqa: E402


def ask(phase, payload):
    print(json.dumps({phase: payload}, ensure_ascii=True), flush=True)
    line = sys.stdin.buffer.readline(65537)
    if len(line) > 65536 or not line.endswith(b"\n"):
        raise ValueError("invalid_response")
    return json.loads(line, object_pairs_hook=session.service.wire._unique)


def run(web, native, row, directory):
    assert row["arm"] == "candidate"
    turn = session.Turn(
        row["text"],
        row["room"],
        Path(row["catalog"]),
        row["catalog_pin"],
        row["kit_pin"],
        lambda packet: ask("planner", packet),
        lambda query: ask("reviewer", query),
        room_options=row["room_options"],
    )
    return fixture.run(web, native, row, directory, resident=turn)


if __name__ == "__main__":
    if not __debug__ or "torch" in sys.modules:
        raise RuntimeError("isolated_checks_required")
    fixture.main(run)
