"""Fit offline pause projections from frozen user-turn features in fixed order."""

from collections import Counter

from home_lamp_review_replay import probes
from home_power_pause_pairs import splits
from home_spoken_pause_probe import _identity, dataset, fit


def examples(names):
    """Keep the original baselines, held-out speech and office suite separate."""
    direct = []
    previous = []
    for kind, _, _, raw, before, _ in probes(names):
        if kind == "power" and not before:
            direct.append(("operate", raw))
        if kind == "pause":
            previous.append(("pause", raw))
    office = [row for pair in zip(direct, previous, strict=True) for row in pair]
    base, historical = dataset([])
    extra, held, original = splits(raw for _, raw in base + office)
    if original != historical:
        raise ValueError("Changed historical suite")
    cases = [("base", base), ("add", extra), ("historical", original), ("new", held), ("office", office)]
    rows = [(g, kind, text) for g, group in cases for kind, text in group]
    if len({_identity(text) for _, _, text in rows}) != len(rows):
        raise ValueError("An utterance appears in multiple groups")
    return rows


def train(names, features, rows):
    """Require caller-provided aligned input identities. Never fit on a held-out group."""
    import numpy as np

    if rows != examples(names):
        raise ValueError("Unexpected order or identity of input features")
    values = np.asarray(features)
    if values.shape != (len(rows), 3, 4096) or not np.isfinite(values).all():
        raise ValueError("Expected a frozen feature triple for each turn")
    counts = Counter(group for group, _, _ in rows)

    def fit_first(n):
        projections = fit(values[:n], [label for _, label, _ in rows[:n]])
        return tuple(np.stack(v) for v in zip(*projections, strict=True))

    return fit_first(counts["base"]), fit_first(counts["base"] + counts["add"])
