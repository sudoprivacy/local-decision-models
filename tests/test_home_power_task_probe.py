from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest
from home_decision_provider import Scorer
from home_power_speech_probe import flags_reported, margins
from home_power_task_probe import contrasts, dataset, fit, load_task_views, review_task


def test_task_sampling_keeps_pairs_together_and_holds_out_whole_phrases():
    first = next(contrasts(held=False))
    train, held = dataset({first[0]})
    assert len(train) == 798 and len(held) == 192
    assert not set(first).intersection(text for _, text in train)
    for samples in (train, held):
        assert [k for k, _ in samples] == ["uniform", "other"] * (len(samples) // 2)
    assert len({text for _, text in train + held}) == len(train + held)
    with pytest.raises(ValueError, match="Overlapping"):
        dataset([held[0][1]])


def test_three_view_binary_fit_separates_task_labels():
    rows = np.array([[[1., 0.], [0., -1.], [1., -1.]], [[-1., 0.], [0., 1.], [-1., 1.]]])
    fitted = fit(rows, ["uniform", "other"])
    assert not flags_reported(margins(rows[0], fitted))
    assert flags_reported(margins(rows[1], fitted))
    with pytest.raises(ValueError):
        fit(rows, ["uniform", "uniform"])


def test_family_review_rejects_an_incomplete_configuration():
    with pytest.raises(ValueError, match="requires attribution"):
        Scorer(SimpleNamespace(review_lamp_families=True))
    with pytest.raises(ValueError, match="requires attribution"):
        Scorer(SimpleNamespace(group_task_veto=["one", "two", "three"]))


def test_verified_task_can_only_return_the_original_advice_or_abstain(tmp_path):
    paths = []
    for i in range(3):
        path = tmp_path / f"{i}.npz"
        np.savez(path, center=np.zeros(4096), weight=np.full(4096, float(i + 1)))
        paths.append(path)
    digests = [sha256(p.read_bytes()).hexdigest() for p in paths]
    views = load_task_views(paths, digests)
    assert all(not a.flags.writeable for view in views for a in view)
    advice = dict(mode="advice", model="m", target="group", action="turn_off", group="selected",
                  members=["a", "b"], executed=False, observed_at="t", inference_ms=42)
    features = np.ones((3, 4096))
    features[0] *= -1
    assert review_task(advice, [features], views) == dict(mode="advice", model="m", target=None, action="clarify",
                                                        observed_at="t", executed=False, inference_ms=42)
    assert review_task(advice, [-features], views) is advice
    assert advice["members"] == ["a", "b"] and advice["action"] == "turn_off"
    for target, action in [("lamp", "turn_on"), ("group", "close_contact"), (None, "clarify")]:
        other = dict(advice, target=target, action=action)
        assert review_task(other, [], views) is other
    with pytest.raises(ValueError, match="triplet"):
        review_task(advice, [], views)
    with pytest.raises(ValueError, match="digest mismatch"):
        load_task_views(paths[::-1], digests)
    with pytest.raises(ValueError, match="distinct"):
        load_task_views(paths, [digests[0]] * 3)
    for weight in (np.zeros(4096), np.ones(4), np.full(4096, np.nan), np.ones(4096, dtype=np.float32)):
        np.savez(paths[0], center=np.zeros(4096), weight=weight)
        digests[0] = sha256(paths[0].read_bytes()).hexdigest()
        with pytest.raises(ValueError, match="task projection"):
            load_task_views(paths, digests)
