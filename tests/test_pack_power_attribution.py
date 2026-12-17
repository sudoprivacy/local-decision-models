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
