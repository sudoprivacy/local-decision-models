import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fit_power_polarity import fit_linear
from score_power_polarity import checked_plan, projected_plans


@pytest.mark.parametrize(
    "role,members,expected",
    [
        ("off", "...-", "...-"),
        ("on", "-..-", None),
        ("hold", "----", None),
        ("on", "+++.", "+++."),
        ("mixed", "+.-.", "+.-."),
        ("mixed", "++++", None),
        ("on", "....", None),
        ("on", None, None),
    ],
)
def test_conflicting_or_partial_direction(role, members, expected):
    assert checked_plan(role, members) == expected


def test_joint_positions_preserve_membership_and_ties():
    weights = dict(
        room_weight=torch.eye(4),
        room_bias=torch.zeros(4),
        lamp_weight=torch.eye(4)[:, :3],
        lamp_bias=torch.zeros(3),
    )
    features = torch.tensor([[0, 1, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=torch.float)
    assert projected_plans(features, "+++", weights) == ("on", "+++", "+.+")
    features[1, :] = 0
    assert projected_plans(features, "+++", weights) == ("on", "+++", None)
    features[0, :] = 0
    assert projected_plans(features, "+++", weights) == ("hold", None, None)
    features[0, 0] = float("nan")
    with pytest.raises(ValueError):
        projected_plans(features, "+++", weights)


def test_balanced_readouts_accept_all_required_classes():
    x = torch.tensor(
        [[5, 0], [4, 1], [4, 0], [0, 5], [1, 4], [0, 4], [-5, -5], [-4, -3]], dtype=torch.float
    )
    truth = [0, 0, 0, 1, 1, 1, 2, 2]
    w, b = fit_linear(x, truth, 3, 0.1)
    assert (x @ w + b).argmax(dim=1).tolist() == truth
    with pytest.raises(ValueError):
        fit_linear(x, truth, 4, 0.1)
