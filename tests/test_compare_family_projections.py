from collections import Counter
from unittest.mock import patch

import pytest
from compare_family_projections import compare, paired_metrics
from home_family_review_cases import TEST, TRAIN, assert_disjoint, challenge_cases
from home_family_review_pairs import AUGMENT, BLIND, augment, partitions


def test_new_holdout_is_unseen_and_training_keeps_opposite_pairs():
    training, holdout = partitions()
    assert len(training) == 1256 and len(holdout) == 160
    assert_disjoint(holdout, [*training, *challenge_cases()])
    assert not set(BLIND) & set((*AUGMENT, *TRAIN, *TEST))
    assert all(any(name in text for name in BLIND) for _, _, text in holdout)
    for rows in (list(augment()), holdout):
        counts = Counter(r[0] for r in rows)
        assert set(counts) == {"only", "except", "all", "hold"}
        direct = [(s, d, t) for s, d, t in rows if s != "hold"]
        for a, b in zip(direct[::2], direct[1::2], strict=True):
            assert a[0] == b[0] and (a[1], b[1]) == ("on", "off") and a[2] != b[2]


def test_report_does_not_net_gains_against_regressions():
    rows = [("only", "on", ""), ("all", "off", ""), ("hold", "hold", ""), ("only", "off", "")]
    report = paired_metrics(rows, [None, "all/off", None, "only/off"],
                            ["only/on", "only/off", "hold/hold", "only/on"])
    assert report["changes"] == {"changed": 4, "gained": 2, "lost": 2, "new_false_named": 2}
    assert report["after"]["wrong_direction"] == 1
    assert report["after"]["false_named"] == 1
    with pytest.raises(ValueError):
        paired_metrics(rows, [None] * 4, [None] * 3)


def test_both_models_share_each_input_once():
    _, held = partitions()
    traces = []

    def collect(scorer, raw, indices):
        assert indices == (16, 24)
        traces.append([raw])
        return traces[-1], None, 0

    def classify(row, model):
        row.append(model)
        return None

    with (patch("home_lamp_layer_capture.collect_layers", collect),
          patch("home_lamp_layer_review.review_layers", classify)):
        report = compare(None, "baseline", "candidate")
    assert traces == [[raw, "baseline", "candidate"] for _, _, raw in held]
    assert report["before"] == report["after"]
    assert report["changes"]["changed"] == 0
