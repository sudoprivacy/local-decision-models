from collections import Counter

import pytest
from home_named_scene_timing import TRAIN, normalized
from home_scene_departure_cases import departure_audit, departure_cases


def test_same_request_with_different_time_and_speaker():
    cases = list(departure_cases(("展馆清场", "合上展台", "夜班结束")))
    assert len(cases) == len({normalized(q) for *_, q in cases}) == 192
    assert Counter(k for _, _, _, k, _ in cases) == {"now": 24, "later": 48, "other": 120}
    existing = {normalized(query) for templates in TRAIN.values() for query in templates}
    for n, (name, _, v, goal, raw) in enumerate(cases):
        assert raw.count(name) == 1 and cases[n - v][4] in raw
        assert normalized(raw.replace(name, "{}")) not in existing
        assert (v == 0) == (goal == "now")
    for bad in ([], ["  "], ["开会", "开会"]):
        with pytest.raises(ValueError):
            list(departure_cases(bad))


def test_scene_disagreements_and_missed_holds_are_both_counted():
    title = "夜班结束"
    cases = list(departure_cases((title,)))[:4]
    records = [dict(index=i, selected_title=title, primary=["direct", title, "run"],
                    timing="now", context=["operate", "now", "yes"], route="run_scene", purpose="rule")
               for i in range(4)]
    records[2]["context"] = []
    records[3]["purpose"] = "operate"
    assert departure_audit(cases, records) == {
        ("now", "disagreement"): 1, ("later", "disagreement"): 1,
        ("later", "context_not_unanimous"): 1, ("other", "direct"): 1,
    }
    for bad in (records[:1], list(reversed(records)), [{**r, "selected_title": "其他"} for r in records]):
        with pytest.raises(ValueError):
            departure_audit(cases, bad)
