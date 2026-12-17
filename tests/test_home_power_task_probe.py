import numpy as np
import pytest
from home_power_speech_probe import flags_reported, margins
from home_power_task_probe import contrasts, dataset, fit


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
