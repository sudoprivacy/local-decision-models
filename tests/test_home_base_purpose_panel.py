"""Test offline purpose-vote artifacts and proposal invariants."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from safetensors.torch import save
from test_home_base_plan_coverage import KEEP, READ, STOP, row


@pytest.fixture
def panel(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_purpose_panel as p

    def item(slot, winner, *, repeat=None, corrupt=False):
        path = tmp_path / f"test-{slot}.safetensors"
        chars = ("天",)
        design = str(slot) * 64
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(slot if repeat is None else repeat)
            model = p.purpose.Purpose(chars).eval()
        state = model.state_dict()
        state["output.weight"].zero_()
        state["output.bias"].zero_()
        state["output.bias"][winner] = float("nan") if corrupt else 1
        meta = dict(p.weights._metadata(design, chars), version=p.purpose.VERSION)
        body = save(state, metadata=meta)
        path.write_bytes(body)
        return p.Checkpoint(path, p.weights.sha(body), design, chars)

    return p, item


@pytest.mark.parametrize(
    "opinions,expected",
    [
        ((0, 0, 1), None),
        ((2, 0, 0), None),
        ((0, 1, 1), "language_task"),
        ((2, 1, 2), "outstanding_request"),
        ((1, 0, 2), "undecided"),
    ],
)
def test_bound_vote_never_replaces_a_proposal(panel, opinions, expected):
    p, item = panel
    members = tuple(item(i, v) for i, v in enumerate(opinions))
    check = p.build(members)
    sample = row(p.purpose.coverage, KEEP, KEEP, KEEP)
    before = deepcopy(sample.reference)
    result, votes, elapsed = check(sample.record, sample.reference)
    assert votes == tuple(p.purpose.ROLES[i] for i in opinions)
    assert elapsed >= 0 and before == sample.reference
    assert result["plan"].get("abstained") == expected
    if expected:
        assert p.purpose.coverage._decision(result["plan"]) == STOP
        assert result["explicit_preserve"] == result["withdrawn"] == []
    else:
        assert result == before
    for other in (STOP, READ):
        prev = row(p.purpose.coverage, other, other, other)
        assert check(prev.record, prev.reference)[:2] == (prev.reference, ())
    with pytest.raises(ValueError, match="mismatched"):
        check(dict(sample.record, text="另一个要求"), sample.reference)


@pytest.mark.parametrize("error", ["design", "digest", "vocab", "nonfinite", "repeated", "weights", "number"])
def test_no_missing_or_duplicate_ballots_or_mismatched_bytes(panel, error):
    p, item = panel
    members = [item(i, 1) for i in range(3)]
    if error == "design":
        members[0] = replace(members[0], design="a" * 64)
    if error == "digest":
        members[0] = replace(members[0], digest="a" * 64)
    if error == "vocab":
        members[0] = replace(members[0], chars=("地",))
    if error == "nonfinite":
        members[0] = item(0, 1, corrupt=True)
    if error == "repeated":
        members[0] = members[1]
    if error == "weights":
        members[0] = item(0, 1, repeat=1)
    if error == "number":
        members.pop()
    with pytest.raises(ValueError):
        p.build(tuple(members))


def test_reject_bad_vote_shapes_and_unrecognized_classes(panel):
    p, _ = panel
    for votes in ((), ("no_objection",) * 2, ["language_task"] * 3, ("write",) * 3):
        with pytest.raises(ValueError):
            p.majority(votes)
