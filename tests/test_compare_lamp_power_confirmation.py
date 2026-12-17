import json
from hashlib import sha256

import pytest
from compare_lamp_power_confirmation import cases, compare


def test_frozen_questions_and_order():
    rows = list(cases())
    assert len(rows) == 576
    # Freeze field and candidate order too. A sorted JSON comparison loses both.
    digest = sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()
    assert digest == "d688743b41ab5a3d456525323bd09f328cd49f200290683cce864450341dc60f"
    for _, _, (first, second) in rows:
        assert first[:2] == second[:2]
        assert list(first[2].items()) == list(reversed(second[2].items()))


def test_hits_and_misses_are_counted_only_for_consensus():
    def choose_pair(first, second):
        state, question, _ = first
        assert set(state) <= {"员工原话", "设备当前电源", "选中灯具"}
        if "选中灯具" not in state:
            return iter(["other", "other"]), 120
        if question.startswith("只看"):
            return iter(["power", "power"]), 130
        return iter(["power", "other"]), 140

    assert compare(choose_pair) == {
        0: dict(positive=64, negative=128, hits=0, false_accepts=0, split=0, median_ms=120),
        2: dict(positive=64, negative=128, hits=64, false_accepts=128, split=0, median_ms=130),
        4: dict(positive=64, negative=128, hits=0, false_accepts=0, split=192, median_ms=140),
    }


@pytest.mark.parametrize("votes", [("power",), ("power", "power", "power"), ("power", "unknown")])
def test_invalid_votes_do_not_count_as_safe_negatives(votes):
    with pytest.raises(ValueError):
        compare(lambda *_: (votes, 1))
