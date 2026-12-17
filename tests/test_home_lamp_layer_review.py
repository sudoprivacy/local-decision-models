from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest
from home_lamp_layer_review import capture_review, load_review, match_reference, review_layers

SCOPE = ["all", "except", "hold", "only"]
DIRECTION = ["hold", "off", "on"]
COMBINATIONS = sorted(["hold/hold"] + [s + "/" + d for s in SCOPE if s != "hold" for d in DIRECTION[1:]])


def model_arrays():
    arrays = {}
    for k, names in enumerate((SCOPE, DIRECTION, COMBINATIONS)):
        arrays[f"n{k}"] = np.asarray(names)
        for layer in (1, 2, 3):
            for view in range(3):
                arrays[f"c{layer}{view}"] = np.zeros(4096)
                arrays[f"w{layer}{view}{k}"] = np.zeros((4096, len(names)))
                for j, tag in enumerate(("only/on", "all/off", "hold/hold")):
                    item = tag.split("/")[k] if k < 2 else tag
                    arrays[f"w{layer}{view}{k}"][j, names.index(item)] = 1
    return arrays


def test_verified_archive_rejects_invalid_order_and_features(tmp_path):
    path = tmp_path / "projection.npz"
    source = model_arrays()
    np.savez(path, **source)
    digest = sha256(path.read_bytes()).hexdigest()
    model = load_review(path, digest)
    assert not model["w120"].flags.writeable
    with pytest.raises(ValueError, match="Unexpected scope"):
        load_review(path, "0" * 64)
    source["n1"] = source["n1"][::-1]
    np.savez(path, **source)
    with pytest.raises(ValueError, match="class order"):
        load_review(path, sha256(path.read_bytes()).hexdigest())
    for x in (np.zeros((3, 3, 4096)), np.zeros((3, 4096)), np.full((3, 3, 4096), np.nan)):
        with pytest.raises(ValueError):
            review_layers(x, model)


def test_requires_two_views_two_layers_and_joint_agreement():
    e = np.eye(3, 4096)
    hidden = e[[[0, 0, 1], [1, 0, 0], [1, 1, 1]]]
    model = model_arrays()
    assert review_layers(hidden, model) == "only/on"
    for v in range(3):
        model[f"w1{v}2"] = model[f"w1{v}2"] * 0
    assert review_layers(hidden, model) is None
    assert review_layers(e[[[0, 1, 2]] * 3], model) is None
    assert review_layers(e[[[0, 0, 0], [1, 1, 1], [2, 2, 2]]], model) is None


def test_confirm_only_identical_action_and_one_independently_identified_lamp():
    text = "先帮我打开书柜灯"
    room = {"devices": [{"product_type": 3, "label": str(i), "display_name": n}
                        for i, n in enumerate(["书柜灯", "客厅灯", "灯带1", "灯带2"])]}
    calls = []

    def run(result, answer):
        def score(items, adapter):
            question, = items
            assert question[0]["员工原话"] == text and answer in question[2] and adapter == "member"
            calls.append(adapter)
            return iter([answer]), 150
        return match_reference(text, room, "0", "turn_on", result, score)

    for result in (None, "only/off", "all/on", "except/on", "hold/hold"):
        assert not run(result, ("书柜灯",))
    assert not calls
    assert run("only/on", ("书柜灯",))
    for reply in ((), ("灯带1", "灯带2"), ("客厅灯",), ("书柜灯", "客厅灯")):
        assert not run("only/on", reply)
    assert len(calls) == 5


def test_scope_collector_resets_even_when_request_is_interrupted():
    from home_jev_choice_readout import purpose_collector

    pending = []
    layer = SimpleNamespace(register_forward_hook=lambda fn: (
        pending.append(fn) or SimpleNamespace(remove=lambda: pending.remove(fn))))
    core = SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace(layers=[layer] * 32)))
    model = SimpleNamespace(get_base_model=lambda: core)
    with pytest.raises(ValueError, match="original"):
        with capture_review(model, [], [], "开卧室灯", None):
            pytest.fail("requires original pass")

    def original():
        pass

    token = purpose_collector.set(original)
    try:
        with pytest.raises(RuntimeError, match="interrupted"):
            with capture_review(model, [], [], "开卧室灯", None):
                assert len(pending) == 2 and purpose_collector.get() is not original
                raise RuntimeError("interrupted")
        assert not pending and purpose_collector.get() is original
    finally:
        purpose_collector.reset(token)
