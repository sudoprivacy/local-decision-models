from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_lamp_power_counterfactuals import ROOMS, contrasts


def test_counterfactual_pairs_keep_members_as_direction_changes():
    for family, names in ROOMS:
        rows = list(contrasts(family, names))
        assert len(rows) == len({text for text, _, _ in rows})
        assert all(goal is None if scope else len(goal) == len(names) for _, scope, goal in rows)
        goals = [g for _, scope, g in rows if scope == 0]
        assert all(g.translate(str.maketrans("+-", "-+")) in goals for g in goals)
        assert "." * len(names) not in goals
        assert {scope for _, scope, _ in rows} == {0, 1, 2, 3}
