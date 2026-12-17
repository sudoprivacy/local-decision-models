import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import home_power_speech_probe as probe


def test_balanced_and_disjoint_phrasing():
    training = probe.training_rows([])
    evaluation = list(probe.contrasts(held=True))
    assert Counter(t for t, _ in training) == {"relay": 192, "direct": 192}
    assert Counter(t for t, _ in evaluation) == {"relay": 80, "direct": 80}
    assert len(set(text for _, text in training + evaluation)) == 544
    with pytest.raises(ValueError, match="disjoint"):
        probe.training_rows([training[-1][1]])


def test_views_are_distinct_and_label_orientation_is_explicit():
    rows = np.array([[[1., 0.], [0., 1.], [-2., 4.]], [[-1., 0.], [0., -1.], [2., -4.]]])
    fit = probe.fit(rows, ["direct", "relay"])
    assert all(v < 0 for v in probe.margins(rows[0], fit))
    assert all(v > 0 for v in probe.margins(rows[1], fit))
    mixed = np.stack([rows[0, 0], rows[1, 1], rows[0, 2]])
    assert [v > 0 for v in probe.margins(mixed, fit)] == [False, True, False]
    with pytest.raises(ValueError):
        probe.margins(mixed, fit[:2])
    with pytest.raises(ValueError):
        probe.margins(np.full_like(mixed, np.nan), fit)
    with pytest.raises(ValueError):
        probe.margins(mixed, [(c, np.full_like(w, np.nan)) for c, w in fit])


@pytest.mark.parametrize("labels", [["relay"], ["relay", "direct", "relay"], ["direct", "err"]])
def test_fit_rejects_unusable_training_set(labels):
    with pytest.raises(ValueError):
        probe.fit(np.ones((len(labels), 3, 8)), labels)


def test_fit_rejects_invalid_views():
    for data in (np.empty((2, 2, 32)), np.zeros((2, 3, 16)), np.full((2, 3, 16), np.nan)):
        with pytest.raises(ValueError):
            probe.fit(data, ["direct", "relay"])


def test_two_positive_views_are_required_to_flag_speech():
    assert probe.flags_reported([0.01, -1, 0.02])
    assert not probe.flags_reported([2, -0.2, 0])
    for values in ([0.1, 0.2], [0, np.inf, 1], [1, 1, np.nan]):
        with pytest.raises(ValueError):
            probe.flags_reported(values)


def test_more_pairs_remain_disjoint_and_remove_whole_pairs():
    rows = probe.expanded_training([])
    assert len(rows) == 768
    assert Counter(k for k, _ in rows) == {"direct": 384, "relay": 384}
    fresh = list(probe.scope_pairs(held=True))
    assert len({t for _, t in fresh + rows + list(probe.contrasts(held=True))}) == 1088
    assert probe.expanded_training([rows[-1][1]]) == rows[:-2]
    assert probe.expanded_training([rows[-2][1]]) == rows[:-2]


def bundle(tmp_path, votes=(1, 1, -1), **changes):
    import hashlib

    from home_power_veto import load_veto

    path = tmp_path / "primary.npz"
    w = np.zeros((4096, 4))
    w[0, 0] = 1
    columns = np.zeros((3, 4096))
    columns[:, 0] = votes
    data = dict(center=np.zeros(4096), weights=w, speech_weights=columns, speech_centers=np.zeros_like(columns))
    np.savez(path, **{**data, **changes})
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        load_veto(path, digest)
    return load_veto(path, digest, allow_attribution=True)


@pytest.mark.parametrize("action", ("turn_on", "turn_off"))
@pytest.mark.parametrize("votes", [(1, -1, 1), (-1, 1, 1), (1, -1, -1), (-1, -1, -1)])
def test_speech_can_only_suppress_an_existing_power_proposal(tmp_path, action, votes):
    import home_power_veto as veto

    model = bundle(tmp_path, votes)
    assert not model.centers.flags.writeable and not model.weights.flags.writeable
    x = np.zeros((3, 4096))
    x[:, 0] = 1
    prior = [model.base] * 2
    proposal = dict(action=action, mode="advice", model="test", executed=False, observed_at="now",
                    inference_ms=12, target="group", members=["A", "B"])
    assert veto.unanimous_on([x], model, prior)
    assert veto.reported_speech(x, model) == probe.flags_reported(votes)
    single = {**proposal, "target": "A"}
    decision = veto.review_power(single, [x], model, prior)
    if probe.flags_reported(votes):
        assert decision["target"] is None and decision["action"] == "clarify"
        assert not decision["executed"] and "members" not in decision
    else:
        assert decision is single
    if action == "turn_on":
        group = veto.review_power(proposal, [x], model, prior)
        assert (group is proposal) != probe.flags_reported(votes)
    for other in ("read", "position", "keep", "hold", "review_restore", "clarify"):
        command = {**proposal, "action": other}
        assert veto.review_power(command, [], model, prior) is command
    with pytest.raises(ValueError):
        veto.review_power(proposal, [x[:2]], model, prior)


@pytest.mark.parametrize("bad", [
    {"speech_weights": np.ones((2, 4096))}, {"speech_centers": np.zeros((3, 4096), dtype="f4")},
    {"speech_weights": np.zeros((3, 4096))}, {"speech_centers": np.full((3, 4096), np.nan)},
])
def test_incomplete_or_invalid_attribution_refused(tmp_path, bad):
    with pytest.raises(ValueError):
        bundle(tmp_path, **bad)
