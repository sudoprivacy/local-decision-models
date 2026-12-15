import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from freeze_lamp_scope_contrasts import build, freeze, render_cases


@pytest.mark.parametrize("held", [True, False])
def test_same_words_depend_on_whether_both_lamps_are_registered(held):
    rows = list(render_cases(["A", "B", "C", "D", "E"], held=held))
    allowed, unavailable = rows[-2:]
    assert allowed[0] == unavailable[0]
    assert allowed[1:] == (["A", "B", "C", "E"], 0, ".-.-")
    assert unavailable[1:] == (["A", "B", "C", "D"], 3, None)


def test_freeze_preserves_reference_cases_and_held_counts(tmp_path):
    old = [{"suite": "archived", "text": "retained example", "names": ["A", "B", "C", "D"], "want": None}]
    train, cases = build(old)
    assert build(old) == (train, cases)
    assert cases[:1] == old
    held = cases[1:]
    assert len(train) == 256 and len(held) == 42
    assert sum(row["want"] is not None for row in held) == 27
    source = tmp_path / "old.json"
    source.write_text(json.dumps(old), encoding="utf8")
    output = tmp_path / "frozen"
    freeze(source, output)
    with pytest.raises(FileExistsError):
        freeze(source, output)

