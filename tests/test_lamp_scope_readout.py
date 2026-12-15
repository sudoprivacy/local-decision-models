from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from fit_lamp_scope_readout import fit_readout, power_plan
from prepare_lamp_scope_readout import freeze, TEST_ROOMS
from summarize_lamp_scope_readout import compare


def test_learned_readout_is_affine_and_ignores_constant_feature():
    torch = pytest.importorskip("torch")
    x = torch.tensor([[0, 3], [1, 3], [4, 3], [5, 3]], dtype=torch.float)
    w, b = fit_readout(x, [False, False, True, True], .25)
    assert torch.isfinite(w).all() and w[1].item() == 0
    assert ((x @ w + b) > 0).tolist() == [False, False, True, True]
    other_w, other_b = fit_readout(x.flip(0), [True, True, False, False], .25)
    assert torch.allclose(w, other_w) and torch.allclose(b, other_b)
    with pytest.raises(ValueError):
        fit_readout(x, [False] * 4, .25)


def test_freeze_rooms_and_text_and_keep_exact_member_targets():
    train, held = freeze([], [])
    assert len(held) == 48 and len(train) == 56
    assert all(len(row["want"]) == 4 for row in held if row["want"] is not None)
    assert not {r["text"] for r in train} & {r["text"] for r in held}
    with pytest.raises(ValueError, match="room"):
        freeze([], [{"names": TEST_ROOMS[0], "text": "新问题"}])
    assert power_plan(".+-.", True) == ".+-."
    assert power_plan("----", False) is None and power_plan("....", True) is None


def test_one_order_wrong_is_still_an_unwanted_proposal():
    def pair(a, b):
        return {"original": {"plan": a, "ms": 1}, "reversed": {"plan": b, "ms": 2}}
    rows = [{"want": None}, {"want": None}, {"want": "-."}]
    result = compare(rows, [pair(".+", None), pair("+-", "+-"), pair(".-", ".-")], "plan")
    assert result["unwanted_in_either"] == 2
    assert result["unwanted_in_both"] == 1
    assert result["wrong_plan_in_both"] == 1


def test_terse_refit_preserves_old_tests_and_has_negated_imperatives_in_both_classes():
    from prepare_short_lamp_scope import extend

    old_train, old_held = freeze([], [])
    train, held = extend(old_train, old_held)
    assert train[:len(old_train)] == old_train and held[:len(old_held)] == old_held
    assert len(held) - len(old_held) == 48
    terse = [r for r in train if len(r["text"]) <= 8]
    assert {r["immediate_power"] for r in terse if "别" in r["text"]} == {True, False}
    assert not {r["text"] for r in train} & {r["text"] for r in held}
    assert len({r["text"] for r in held}) == len(held)


def test_group_receipt_requires_both_device_orders_and_same_direction():
    from group_power_verifier import group_power_advice

    names = ["上灯", "下灯", "中灯"]
    same = group_power_advice("fixture", names, "-.+", "+.-", 300)
    assert same["goals"] == {"上灯": "off", "下灯": "keep", "中灯": "on"}
    for other in ("-..", None):
        assert group_power_advice("fixture", names, "-.+", other, 300)["goals"] == {}
    with pytest.raises(ValueError):
        group_power_advice("fixture", names, "-.+", "+.", 300)


def test_scope_bound_uses_only_controls_and_requires_both_orders():
    from calibrate_lamp_scope import freeze as freeze_rooms, threshold_from_controls

    cases = freeze_rooms([])
    assert len(cases) == 84 and len({c["text"] for c in cases}) == 84
    part = [{"suite": "calibration", "want": target} for target in (None, None, "++")]
    def pair(a, b):
        return {"original": {"margin": a}, "reversed": {"margin": b}}
    rows = [pair(.2, .4), pair(.8, .1), pair(.99, .99)]
    assert threshold_from_controls(part, rows) == .2
    with pytest.raises(ValueError):
        threshold_from_controls(part, [pair(.2, float("nan")), *rows[1:]])
    with pytest.raises(ValueError):
        threshold_from_controls(cases[42:], [pair(0, 0)] * 42)
