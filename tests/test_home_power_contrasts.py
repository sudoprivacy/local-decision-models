import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import home_power_contrasts as contrasts
import home_power_purpose_probe as old


def test_independent_contrasts_and_exclusion():
    blind = contrasts.unique(contrasts.unseen())
    dev = old.unique(old.withheld())
    held = [("reserved", label, text) for label, text in blind + dev]
    training = contrasts.training_split(held)
    assert Counter(label for label, _ in training) == {"on": 216, "off": 216, "hold": 448, "other": 292}
    assert Counter(label for label, _ in blind) == {"on": 30, "off": 30, "hold": 60, "other": 36}
    assert len({s for _, s in training + blind + dev}) == 1172 + 156 + 120
    assert set(old.unique(old.lessons())) < set(training)
    omit = training[-1]
    assert set(contrasts.training_split([*held, ("extra", "unknown", omit[1])])) == set(training) - {omit}


def test_revocation_and_positive_command_are_separate_examples():
    rows = dict((text, label) for label, text in contrasts.contrasts())
    for text, label in rows.items():
        if text.startswith("我可没让你"):
            embedded = text[len("我可没让你"):-len("，全都不要碰")]
            assert label == "hold" and rows[embedded] in ("on", "off")
    assert sum(text.startswith("我可没让你") for text in rows) == 16
