"""Reproduce the synthetic named-family review trial without any gateway or employee session."""

from collections import Counter
from pathlib import Path
from statistics import median

from home_family_review_cases import assert_disjoint, challenge_cases, training_cases

LABELS = frozenset(f"{scope}/{direction}" for scope in ("all", "only", "except") for direction in ("on", "off"))
HOLD = "hold/hold"


def aggregate(examples, predictions):
    """Treat a missing opinion as an abstention. Never count it as correct on a negative."""
    totals = Counter()
    for (scope, direction, _), vote in zip(examples, predictions, strict=True):
        want = f"{scope}/{direction}"
        if want not in LABELS | {HOLD} or vote not in LABELS | {HOLD, None}:
            raise ValueError("Unknown joint label")
        bucket = "named" if scope == "only" else "control"
        totals[bucket] += 1
        if vote == want:
            totals[f"{bucket}_exact"] += 1
        if vote is None:
            totals[f"{bucket}_abstain"] += 1
        if vote in {"only/on", "only/off"} and vote != want:
            totals["wrong_direction" if scope == "only" else "false_named"] += 1
    if not totals:
        raise ValueError("No predictions")
    return dict(totals)


def run(scorer, artifact: Path):
    """Capture the purpose pass and fit on training rows only. Keep the artifact private."""
    import numpy as np
    from home_lamp_layer_capture import collect_layers
    from home_lamp_layer_review import load_review, review_layers
    from home_lamp_layer_training import fit_review, save_review

    train, test = list(training_cases()), list(challenge_cases())
    assert_disjoint(train, test)
    if artifact.exists():
        raise FileExistsError(artifact)
    features = np.empty((len(train), 3, 3, 4096), dtype=np.float32)
    for index, (_, _, text) in enumerate(train):
        features[index] = collect_layers(scorer, text, indices=(16, 24))[0]
    model = fit_review(features, [(scope, direction) for scope, direction, _ in train])
    digest = save_review(artifact, model)
    restored = load_review(artifact, digest)
    if set(restored) != set(model) or not all(np.array_equal(v, restored[k]) for k, v in model.items()):
        raise ValueError("Saved weights differ")
    votes, elapsed = [], []
    for _, _, text in test:
        x, _, cost = collect_layers(scorer, text, indices=(16, 24))
        votes.append(review_layers(x, restored))
        elapsed.append(cost)
    return {"training": len(train), "evaluation": aggregate(test, votes),
            "purpose_median_ms": median(elapsed), "artifact_sha256": digest}
