"""The diagnostic can vote on handoff only, never choose an action."""

from pathlib import Path

import pytest


@pytest.fixture
def sample(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_handoff_review as diagnostic

    from ldm.home_base_yeelight import from_snapshot

    room = from_snapshot(
        "样板间",
        dict(
            devices=[
                dict(label="吊灯", product_type=3, state={}),
                dict(label="控制板", product_type=13, state=dict(channel_power={"1": None})),
            ]
        ),
    )
    return diagnostic, room, "关掉吊灯和控制板背光，先别动，等我说开始"


@pytest.mark.parametrize(
    ("votes", "wanted"),
    [
        ([[0, 1], [1, 0]], "retain"),
        ([[1, 0], [0, 1]], "withdraw"),
        ([[1, 0], [1, 0]], None),
        ([[0.5, 0.5], [1, 0]], None),
    ],
)
def test_requires_consistent_meaning_in_both_orders(sample, votes, wanted):
    diagnostic, room, text = sample
    batches = []

    def score(batch):
        batches.append(batch)
        (left, q1), (right, q2) = batch
        assert left == right and left is not right
        assert left["用户原话"] == text
        assert q1["question"] == q2["question"]
        assert q1["options"] == q2["options"][::-1]
        return votes, 9

    decision, result = diagnostic.review(room, text, score)
    assert len(batches) == 1 and result["ms"] == 9
    assert decision == wanted


def test_unsupported_scope_and_bad_scores_fail_closed(sample):
    diagnostic, room, text = sample
    with pytest.raises(ValueError, match="not_one_lamp"):
        diagnostic.review(room, "只开吊灯", lambda _: pytest.fail("out of scope"))
    with pytest.raises(ValueError):
        diagnostic.review(room, text, lambda _: ([[0, 1], [1, 0.8]], 2))
