"""Offline direction probe for a single lamp. No routing, dispatch, or access checks."""

from collections import Counter

from home_lamp_idiom_cases import contrasts, disjoint
from home_lamp_layer_review import majority
from home_lamp_review_replay import FORMS
from home_power_purpose_probe import classify, fit
from home_spoken_pause_probe import _identity


def examples(names):
    """Keep the fixture order identical to the two feature captures."""
    from fit_lamp_pause_reviews import examples as pause_examples

    speech = pause_examples(names)
    office = [(lamp, form.format(lamp), "power", op) for op, form in FORMS for lamp in names]
    train, test = list(contrasts(False)), list(contrasts(True))
    disjoint(train, test, office)
    lights = []
    for group, rows in [("train", train), ("held", test), ("office", office)]:
        for _, text, kind, direction in rows:
            lights.append((group, text, direction if kind == "power" else "other", kind))
    direct = [text for side, kind, text in speech if side == "office" and kind == "operate"]
    if direct != [item[1] for item in office]:
        raise ValueError("Mismatched office order")
    withdrawn = []
    for i, (side, kind, text) in enumerate(speech):
        if kind == "pause":
            group = "train" if side in ("base", "add") else side
            withdrawn.append((i, group, text, "hold", "pause"))
    keys = [_identity(item[1]) for item in lights] + [_identity(item[2]) for item in withdrawn]
    if len(keys) != len(set(keys)) or not all(keys):
        raise ValueError("Repeated utterance across feature collections")
    return lights, withdrawn


def study(names, lamp_features, speech_features):
    """Use final-layer views only. Report every disagreement without resolving it."""
    import numpy as np

    lights, withdrawn = examples(names)
    if (lamp_features.shape != (len(lights), 3, 4096)
            or speech_features.shape != (2 * len(withdrawn), 3, 4096)
            or not all(np.isfinite(x).all() for x in (lamp_features, speech_features))):
        raise ValueError("Incomplete or invalid representations")
    if not np.allclose(lamp_features[-60:], speech_features[-120::2], rtol=0, atol=0):
        raise ValueError("The same employee requests had different frozen representations")
    rows = lights + [item[1:] for item in withdrawn]
    features = np.concatenate((lamp_features, speech_features[[item[0] for item in withdrawn]]))
    train = [i for i, row in enumerate(rows) if row[0] == "train"]
    test = [i for i, row in enumerate(rows) if row[0] != "train"]
    labels = [rows[i][2] for i in train]
    if Counter(labels) != {"on": 72, "off": 72, "other": 288, "hold": 480}:
        raise ValueError("Unexpected supervision")
    scores = []
    for j in range(3):
        model = fit(features[train, j], labels, 0.5)
        scores.append(classify(features[test, j], model))
    for i, ratings in zip(test, zip(*scores, strict=True), strict=True):
        group, _, label, kind = rows[i]
        vote = majority([pred for pred, _ in ratings])
        yield group, kind, label, vote
