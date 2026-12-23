import json
import math
import sys
from copy import deepcopy

import pytest

from scripts.check_office_score_history import History, audit, main


def history(turns, texts=("A", "B", "C"), time="original"):
    h = History()
    for turn, text in zip(turns, texts, strict=True):
        fields = {"office_turn": turn, "state": {"time": time, "lighting": [1, 2]}}
        untouched = deepcopy(fields)
        h.record("room", fields, text)
        assert fields == untouched
    return h


def test_match_independent_request_ids_and_grouping():
    reference = history(["one", "one", "two"])
    assert reference.compare(history(["a", "a", "b"])) == 3
    with pytest.raises(ValueError, match="position 2"):
        reference.compare(history(["a", "b", "b"]))
    with pytest.raises(ValueError, match="position 1"):
        reference.compare(history(["a", "a", "b"], texts=("B", "A", "C")))
    with pytest.raises(ValueError, match="position 1"):
        reference.compare(history(["a", "a", "b"], time="new"))
    with pytest.raises(ValueError):
        reference.compare(reference)
    with pytest.raises(ValueError):
        reference.compare(History())


def test_history_keeps_input_order_but_ignores_json_key_order():
    a, b = History(), History()
    a.record("scene", {"a": [1, 2], "b": False}, "Ask")
    b.record("scene", {"b": False, "a": [1, 2]}, "Ask")
    assert a.compare(b) == 1
    a.record("room", {"a": [1, 2]}, "Ask")
    b.record("room", {"a": [2, 1]}, "Ask")
    with pytest.raises(ValueError, match="position 2"):
        a.compare(b)


def series():
    def measure(kind, total, p90):
        return dict(stage="measured", kind=kind, n=36, total=total, p90=p90)
    return [
        dict(stage="baseline_start"),
        measure("mixed_before", 8000, 500),
        measure("spaced_before", 9000, 550),
        dict(stage="switch"),
        dict(stage="ready"),
        measure("mixed_after", 6800, 525),
        measure("spaced_after", 8100, 500),
        dict(stage="ordered_comparison", requests=637, identical=True, writes=0),
        dict(stage="accepted", writes=0),
    ]


def test_two_histories_pass_independently_and_export_only_aggregates():
    seq = series()
    seq[1]["private"] = "unused"
    assert audit(seq) == {
        "mixed": dict(total_ms=[8000, 6800], p90_ms=[500, 525], saved_percent=15),
        "spaced": dict(total_ms=[9000, 8100], p90_ms=[550, 500], saved_percent=10),
    }


@pytest.mark.parametrize("index", range(1, 9))
def test_omitted_or_repeated_evidence(index):
    seq = series()
    with pytest.raises(ValueError):
        audit(seq[:index] + seq[index + 1:])
    with pytest.raises(ValueError):
        audit(seq[:index] + [seq[index]] + seq[index:])


@pytest.mark.parametrize("index,key,value", [
    (1, "n", 35), (2, "total", math.nan), (2, "p90", True),
    (5, "total", 7360), (5, "p90", 525.1), (6, "total", 8280),
    (6, "p90", math.inf), (6, "p90", 578), (7, "identical", 1), (7, "requests", 636),
    (7, "writes", 1), (8, "writes", 1), (8, "stage", "rollback_verified"),
])
def test_failures_do_not_average_away(index, key, value):
    seq = series()
    seq[index][key] = value
    with pytest.raises(ValueError):
        audit(seq)


@pytest.mark.parametrize("valid", [True, False])
def test_cli_does_not_expose_records(tmp_path, capsys, monkeypatch, valid):
    path = tmp_path / "synthetic.jsonl"
    events = series()
    events[0]["note"] = "private-content"
    if not valid:
        events.insert(-1, {"stage": "rollback", "cause": "private-error"})
    path.write_text("".join(json.dumps(r) + "\n" for r in events))
    monkeypatch.setattr(sys, "argv", ["score-history", str(path)])
    if valid:
        main()
    else:
        with pytest.raises(SystemExit, match="2"):
            main()
    captured = capsys.readouterr()
    assert "private" not in captured.out + captured.err
    assert str(path) not in captured.out + captured.err
    if valid:
        assert json.loads(captured.out) == audit(events)
    else:
        assert not captured.out
