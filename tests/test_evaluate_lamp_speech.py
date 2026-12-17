from collections import Counter

import pytest
from evaluate_lamp_speech import cases, result, summarize

CATALOG = ("轨道灯", "装饰灯带1", "装饰灯带2", "餐灯")
PAIR = CATALOG[1:3]
EXAMPLES = list(cases(CATALOG, "装饰灯带", PAIR))


def reply(case, t=1):
    return dict(case=case.kind, raw_preserved=True, reads=1, observed=str(t), elapsed=t,
                action=case.expected, selected=list(case.labels))


def test_same_text_opposite_states_mapped_to_keep():
    assert len(EXAMPLES) == 88
    assert Counter(c.kind for c in EXAMPLES)["already"] == 24
    for c in EXAMPLES:
        if c.kind in ("plain", "spoken"):
            changed, satisfied = [x for x in EXAMPLES if x.text == c.text]
            assert changed.expected == ("turn_off" if changed.power_before else "turn_on")
            assert satisfied.labels == c.labels and satisfied.expected == "keep"
            assert changed.power_before != satisfied.power_before


def test_all_cases_covered_without_inferred_names():
    assert len({(x.text, x.power_before) for x in EXAMPLES}) == 88
    with pytest.raises(ValueError):
        list(cases(CATALOG, "靠墙灯", ("外灯", "外灯")))
    for case in EXAMPLES:
        row = reply(case)
        if case.expected == "no_dispatch":
            row.update(action="hold")
        if len(case.labels) > 1:
            row.update(kind="group", approved_members=len(case.labels))
        assert result(case, row) == "correct"


def test_do_not_count_an_omitted_or_unbound_member():
    case = next(c for c in EXAMPLES if c.kind == "family")
    row = reply(case)
    assert result(case, row) == "binding_mismatch"
    row.update(kind="group", approved_members=2)
    for names in ([PAIR[0]], [PAIR[0], PAIR[0]], CATALOG):
        assert result(case, {**row, "selected": list(names)}) == "unexpected_action"


@pytest.mark.parametrize("kind", ["reported", "explain", "cancel", "already"])
def test_writes_on_passive_turns_count_as_unexpected(kind):
    case = next(c for c in EXAMPLES if c.kind == kind)
    row = dict(reply(case), action="turn_off")
    assert result(case, row) == "unexpected_action"
    assert result(case, dict(row, raw_preserved=False)) == "invalid"


def test_no_drop_reorder_reuse_or_export_in_report():
    subset = EXAMPLES[:2]
    records = [dict(reply(c, i + 1), index=i, preset=c.power_before) for i, c in enumerate(subset)]
    out = summarize(subset, records)
    assert out["already"] == dict(n=1, correct=1, median_ms=2, p95_ms=2)
    assert all(c.text not in str(out) for c in EXAMPLES)
    for failed in [
        records[:1], list(reversed(records)), [records[0], dict(records[1], observed="1")],
        [records[0], dict(records[1], preset=records[0]["preset"])],
        [records[0], dict(records[1], index=0)],
    ]:
        with pytest.raises(ValueError):
            summarize(subset, failed)
