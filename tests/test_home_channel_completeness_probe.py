from copy import deepcopy

import pytest
from home_channel_completeness_probe import (
    completeness_questions,
    ratify,
    sample_channel_requests,
    validate_samples,
)


def test_frozen_channels_balance_before_and_goal():
    rooms = [{"label": "模块甲", "display_name": "双路乙", "product_type": 7,
              "state": {"channel_power": {"1": True, "2": False}}},
             {"label": "灯", "product_type": 3}]
    before = deepcopy(rooms)
    rows = list(sample_channel_requests(rooms))
    assert rooms == before
    assert len(rows) == 36 and validate_samples(rows, [])["cross"] == 8
    for ch in (1, 2):
        matches = [row for row in rows if row[2] == ch]
        assert sum(g is None for _, _, _, _, g, _ in matches) == 10
        assert sum(g is b for _, _, _, b, g, _ in matches) == 2
        assert sum(g is not None and g is not b for _, _, _, b, g, _ in matches) == 6
    with pytest.raises(ValueError):
        validate_samples(rows, [rows[0][-1]])
    with pytest.raises(ValueError):
        validate_samples(rows + rows, [])


def test_no_target_hint_or_utterance_rewriting_and_no_vote_can_supply_an_action():
    raw = " 原话中保留空格。 "
    assert all(data == {"员工原话": raw} for data, _, _ in completeness_questions(raw))
    for action in ("open_contact", "close_contact"):
        assert ratify(action, iter([action, "one", "only"]))
        for candidate in ("read", "clarify", "hold", "open_contact", "close_contact"):
            if candidate != action:
                assert not ratify(candidate, (action, "one", "only"))
        for partial in [(action, "one"), (action, "multiple", "only"), (action, "one", "other")]:
            assert not ratify(action, partial)
