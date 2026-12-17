from itertools import product

import numpy as np
import pytest
from home_lamp_layer_review import load_review, review_layers
from home_lamp_layer_training import fit_review, save_review


def test_artifact_replays_independent_scope_direction_and_joint_results(tmp_path):
    cases = [*product(("all", "only", "except"), ("on", "off")), ("hold", "hold")]
    values = np.repeat(np.eye(7, 4096, dtype=np.float32)[:, None, None, :], 3, axis=1).repeat(3, axis=2)
    fitted = fit_review(values, cases)
    path = tmp_path / "freeze.npz"
    restored = load_review(path, save_review(path, fitted))
    assert len(restored) == 39
    for features, (g, d) in zip(values, cases, strict=True):
        assert review_layers(features, restored) == g + "/" + d
    with pytest.raises(FileExistsError):
        save_review(path, fitted)
    with pytest.raises(ValueError, match="classes"):
        fit_review(values[:-1], cases[:-1])
    with pytest.raises(ValueError, match="three training"):
        fit_review(values[:, :2], cases)
    with pytest.raises(ValueError, match="representation"):
        fit_review(np.zeros_like(values), cases)
