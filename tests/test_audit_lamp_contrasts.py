import pytest
from audit_lamp_contrasts import compare
from compare_lamp_scope import held_out


def paired():
    for i, (kind, _, plan) in enumerate(held_out(("W", "X", "Y", "Z"))):
        for mode in (False, True):
            yield dict(i=i, kind=kind, mode=mode, write=False, executed=False,
                       op="clarify", n=0, exact=False if plan else None)


def test_distinguish_failed_scope_from_partial_or_withheld_mixed_requests():
    rows = list(paired())
    rows[8].update(op="turn_on", write=True, n=2)
    rows[9].update(op="turn_on", write=True, n=1, exact=True)
    rows[20].update(op="turn_on", write=True, n=1)
    summary = compare(reversed(rows))
    assert summary["one"] == {"expanded -> exact": 1, "unresolved -> unresolved": 31}
    assert summary["power_curtain"] == {"incomplete_or_unwanted -> withheld": 1, "withheld -> withheld": 7}
    assert summary["power_brightness"] == {"withheld -> withheld": 8}
    assert sum(sum(group.values()) for group in summary.values()) == 128


@pytest.mark.parametrize("change", [
    {"i": -1}, {"mode": True}, {"kind": "unknown"}, {"exact": True}, {"executed": True}, {"op": "turn_off"},
    {"exact": True, "n": 1, "op": "turn_on", "write": True},
    {"exact": True, "n": 2, "op": "turn_off", "write": True},
    {"write": False, "op": "unclassified"}, {"exact": None}, {"write": True}, {"n": True},
])
def test_reject_mismatched_evidence(change):
    rows = list(paired())
    rows[0].update(change)
    with pytest.raises(ValueError):
        compare(rows)


def test_missing_reply_and_false_success_on_controls():
    rows = list(paired())
    with pytest.raises(ValueError):
        compare(rows[:-1])
    rows[-1]["exact"] = True
    with pytest.raises(ValueError):
        compare(rows)
