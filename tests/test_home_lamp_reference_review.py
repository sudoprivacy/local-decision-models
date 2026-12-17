from hashlib import sha256
from itertools import product

import numpy as np
import pytest
from home_lamp_grounding_cases import grounding_pairs
from home_lamp_layer_review import component_votes, load_references, load_review, review_layers
from home_lamp_layer_training import fit_references, save_review
from home_lamp_reference_review import FIELDS, KINDS, datasets


def test_fixture_pairs_swap_names_not_command_and_never_infer_position_from_rank():
    rows = list(grounding_pairs())
    assert len(rows) == 160
    for first, second in zip(rows[::2], rows[1::2], strict=True):
        assert (first.category, first.text, first.before) == (second.category, second.text, second.before)
        assert first.names == tuple(second.names[i] for i in (2, 1, 0, 3))
        assert first.target == {0: 0, 1: 4, 4: 1, 5: 5}[second.target]
        if first.category == "unmapped":
            assert not first.target and first.action == second.action == "clarify"
        if first.category == "multiple":
            assert first.target == 5
        if first.category == "registered":
            assert first.names[0 if first.target == 1 else 2] in first.text


def test_independent_evaluation_and_replay():
    train, test, replay = datasets()
    assert list(map(len, (train, test, replay))) == [1536, 520, 80]
    for part in (train, test):
        assert {(kind, field) for kind, field, _ in part} == set(product(KINDS, FIELDS)) | {("hold", "hold")}
    assert {line for _, _, line in replay} == {row.text for row in grounding_pairs()}
    assert len({line for part in (train, test, replay) for _, _, line in part}) == 2136


def test_joint_task_training_and_schema(tmp_path):
    pairs = [*product(KINDS, FIELDS), ("hold", "hold")]
    arr = np.random.default_rng(613).normal(size=(len(pairs), 3, 3, 4096))
    model = fit_references(arr, pairs)
    path = tmp_path / "lamp.npz"
    digest = save_review(path, model)
    assert digest == sha256(path.read_bytes()).hexdigest()
    loaded = load_references(path, digest)
    for row, (role, attribute) in zip(arr, pairs, strict=True):
        outcome = role + "/" + attribute
        assert component_votes(row, loaded) == (role, attribute, outcome)
        assert review_layers(row, loaded) == outcome
    with pytest.raises(ValueError, match="class order"):
        load_review(path, digest)
    with pytest.raises(ValueError, match="Incomplete"):
        fit_references(arr[1:], pairs[1:])
    with pytest.raises(ValueError, match="Unexpected scope readout"):
        load_references(path, "0" * 64)
