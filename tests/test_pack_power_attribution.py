import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import home_power_veto as veto
import pack_power_attribution as packer


def prepared(tmp_path):
    args = []
    for j, key in enumerate(("primary", "purpose", "end", "mean")):
        path = tmp_path / (key + ".npz")
        if j:
            np.savez(path, center=np.zeros(4096), weight=np.full(4096, float(j)))
        else:
            np.savez(path, center=np.ones(4096), weights=np.eye(4096, 4))
        args.extend(["--" + key, str(path), hashlib.sha256(path.read_bytes()).hexdigest()])
    return args + ["--output", str(tmp_path / "new.npz")]


def test_adaptor_is_independently_pinned_and_keeps_the_prior_power_review(tmp_path, capsys):
    args = prepared(tmp_path)
    packer.main(args)
    digest = capsys.readouterr().out.strip()
    model = veto.load_veto(args[-1], digest, allow_attribution=True)
    assert isinstance(model, veto.AttributedPower)
    for x, y in zip(model.base, veto.load_veto(*args[1:3]), strict=True):
        np.testing.assert_array_equal(x, y)
    assert model.weights[:, 0].tolist() == [1., 2., 3.]
    with pytest.raises(FileExistsError):
        packer.main(args)


@pytest.mark.parametrize("index", [2, 5, 8, 11])
def test_mismatched_inputs_never_publish_a_bundle(tmp_path, index):
    args = prepared(tmp_path)
    args[index] = "0" * 64
    with pytest.raises(ValueError):
        packer.main(args)
    assert not Path(args[-1]).exists()


def test_rejects_invalid_dimension_before_export(tmp_path):
    args = prepared(tmp_path)
    np.savez(args[4], center=np.ones(4096), weight=np.zeros(4096))
    args[5] = hashlib.sha256(Path(args[4]).read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        packer.main(args)
    assert not Path(args[-1]).exists()


def pause_args(tmp_path, signs=(1., -1., 1.)):
    args = prepared(tmp_path)
    for name, sign in zip(("purpose", "end", "mean"), signs, strict=True):
        path = tmp_path / ("pause-" + name + ".npz")
        np.savez(path, center=np.zeros(4096), weight=np.full(4096, sign))
        args.extend(["--pause-" + name, str(path), hashlib.sha256(path.read_bytes()).hexdigest()])
    return args


@pytest.mark.parametrize("signs,withdraw", [((1., -1., 1.), True), ((-1., 1., -1.), False)])
def test_pause_considers_only_single_lamp_and_preserves_original_receipts(tmp_path, capsys, signs, withdraw):
    args = pause_args(tmp_path, signs)
    packer.main(args)
    digest = capsys.readouterr().out.strip()
    with pytest.raises(ValueError):
        veto.load_veto(args[13], digest)
    model = veto.load_veto(args[13], digest, allow_attribution=True)
    assert model.pause[1][:, 0].tolist() == list(signs)
    assert all(not x.flags.writeable for x in model.pause)
    proposal = dict(mode="advice", target="L1", action="turn_off", model="test",
                    observed_at="now", inference_ms=82, executed=False, extra="discard if withdrawn")
    room = [dict(product_type=3, label="L1"), dict(product_type=13, label="P1")]
    for change in ({"action": "keep"}, {"action": "read"}, {"action": "clarify"}, {"action": "hold"},
                   {"target": "P1"}, {"target": "unknown"}, {"target": "group"}, {"members": ["L1", "L2"]}):
        other = {**proposal, **change}
        assert veto.review_single_pause(other, [], model, room) is other
    for feature in ([], [np.ones((2, 4096))], [np.full((3, 4096), np.nan)]):
        with pytest.raises(ValueError):
            veto.review_single_pause(proposal, feature, model, room)
    features = [np.ones((3, 4096))]
    with pytest.raises(ValueError):
        veto.review_single_pause({**proposal, "executed": True}, features, model, room)
    for action in ("turn_on", "turn_off"):
        initial = {**proposal, "action": action}
        final = veto.review_single_pause(initial, features, model, room)
        if withdraw:
            assert final == dict(mode="advice", target=None, action="clarify", model="test",
                                 observed_at="now", inference_ms=82, executed=False)
        else:
            assert final is initial
        assert initial["action"] == action


@pytest.mark.parametrize("bad", ["missing", "empty", "digest"])
def test_pause_pack_requires_all_three_valid_views(tmp_path, bad):
    args = pause_args(tmp_path, (1., 1., 0. if bad == "empty" else -1.))
    if bad == "missing":
        args = args[:-3]
    if bad == "digest":
        args[-1] = "0" * 64
    with pytest.raises(ValueError):
        packer.main(args)
    assert not Path(args[13]).exists()
